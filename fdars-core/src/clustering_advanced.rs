//! Advanced functional clustering algorithms.
//!
//! This module provides four advanced functional clustering paradigms beyond the
//! basic k-means and fuzzy c-means found in [`clustering`](crate::clustering):
//!
//! - **DBSCAN** ([`dbscan_fd`]): Density-based clustering over precomputed functional
//!   L2 distances. Discovers clusters of arbitrary shape and flags noise curves as
//!   [`None`] in the assignment vector. No need to specify k.
//!
//! - **kCFC** ([`kcfc_cluster`]): K-means-style assignment loop where each cluster's
//!   centroid is replaced by a per-cluster FPCA model. A curve is assigned to the
//!   cluster whose FPCA basis produces the smallest reconstruction error.
//!
//! - **funFEM** and **Align-and-Cluster**: Discriminative-subspace GMM clustering and
//!   elastic joint clustering — implemented in plan 33-03.
//!
//! All algorithms are strictly additive relative to the existing `clustering` module.
//! No existing public signature is modified.

use crate::alignment::{AffineRegistrationConfig, AffineWarps, LinearWarpClass};
use crate::distance::try_l2_distance_matrix;
use crate::error::FdarError;
use crate::grid::fpca_weights;
use crate::linalg::small_unit;
use crate::matrix::FdMatrix;
use crate::regression::{fdata_to_pc, FpcaResult};
use rand::prelude::*;
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

// ────────────────────────────────────────────────────────────────────────────
// DBSCAN over functional L2 distances
// ────────────────────────────────────────────────────────────────────────────

/// Configuration for DBSCAN density clustering over functional data.
///
/// DBSCAN discovers clusters of arbitrary shape by expanding dense
/// regions of curves in functional L2 distance space. Curves that
/// do not belong to any dense region are flagged as noise ([`None`]
/// in [`DbscanResult::cluster`]).
///
/// ## Distance units
///
/// `eps` is in the same units as `l2_distance_matrix` — that is,
/// functional L2 distance with Simpson's-rule integration weights.
/// If one of them is not positive, trapezoidal weights are used, see
/// [`simpsons_weights`](crate::helpers::simpsons_weights).
/// For a constant-1 curve on `argvals` spanning \[0, 1\], the L2 norm
/// is ≈ 1.0. As a practical starting point, set `eps` to a fraction
/// (e.g. 0.1–0.5) of the dataset's median pairwise L2 distance:
///
/// ```
/// # use fdars_core::distance::l2_distance_matrix;
/// # use fdars_core::matrix::FdMatrix;
/// # let data = FdMatrix::zeros(10, 20);
/// # let argvals: Vec<f64> = (0..20).map(|i| i as f64 / 19.0).collect();
/// let dist = l2_distance_matrix(&data, &argvals);
/// let n = data.nrows();
/// let mut upper: Vec<f64> = Vec::new();
/// for i in 0..n {
///     for j in (i + 1)..n {
///         upper.push(dist[(i, j)]);
///     }
/// }
/// upper.sort_by(|a, b| a.partial_cmp(b).unwrap());
/// let median_dist = upper[upper.len() / 2];
/// let eps = 0.3 * median_dist; // start here, tune as needed
/// let _ = eps;
/// ```
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct DbscanConfig {
    /// Neighbourhood radius in functional L2 distance units (default: 0.5).
    ///
    /// Must be strictly positive (`eps > 0`). A tiny positive value makes
    /// every curve a noise point; a very large value merges everything into
    /// one cluster.
    pub eps: f64,
    /// Minimum number of curves (including the point itself) required in the
    /// `eps`-neighbourhood for a point to be considered a core point (default: 3).
    ///
    /// Must be ≥ 1.
    pub min_points: usize,
}

impl Default for DbscanConfig {
    fn default() -> Self {
        Self {
            eps: 0.5,
            min_points: 3,
        }
    }
}

/// Result of DBSCAN density clustering over functional data.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct DbscanResult {
    /// Cluster assignment for each curve.
    ///
    /// `None` = noise (not part of any dense cluster).
    /// `Some(c)` = cluster index `c` (0-based, contiguous).
    pub cluster: Vec<Option<usize>>,
    /// Number of discovered clusters (excludes noise points).
    pub n_clusters: usize,
    /// Number of noise points (curves assigned `None`).
    pub n_noise: usize,
    /// Precomputed n × n pairwise L2 distance matrix used internally.
    pub distances: FdMatrix,
}

/// Run DBSCAN over functional L2 distances.
///
/// Discovers arbitrarily-shaped clusters in functional data by expanding
/// dense regions. Curves not reachable from any core point are labelled
/// noise (`None`).
///
/// # Arguments
///
/// * `data` — Functional data matrix (n × m, column-major).
/// * `argvals` — Evaluation grid (length m).
/// * `config` — Algorithm parameters; see [`DbscanConfig`].
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `n == 0`, `m == 0`, or
/// `argvals.len() != m`.  Returns [`FdarError::InvalidParameter`] if
/// `config.eps <= 0` or `config.min_points == 0`.
///
/// # Examples
///
/// ```
/// use fdars_core::clustering_advanced::{dbscan_fd, DbscanConfig};
/// use fdars_core::matrix::FdMatrix;
/// use std::f64::consts::PI;
///
/// // Two tight clusters of 5 sin curves each, well separated
/// let m = 30;
/// let n = 10;
/// let t: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
/// let mut col_major = vec![0.0_f64; n * m];
/// for i in 0..5 {
///     for (j, &tj) in t.iter().enumerate() {
///         col_major[i + j * n] = (2.0 * PI * tj).sin();
///     }
/// }
/// for i in 5..10 {
///     for (j, &tj) in t.iter().enumerate() {
///         col_major[i + j * n] = (2.0 * PI * tj).sin() + 5.0;
///     }
/// }
/// let data = FdMatrix::from_column_major(col_major, n, m).unwrap();
///
/// let mut cfg = DbscanConfig::default();
/// cfg.eps = 1.0;
/// cfg.min_points = 2;
/// let result = dbscan_fd(&data, &t, &cfg).unwrap();
/// assert_eq!(result.n_clusters, 2);
/// assert_eq!(result.n_noise, 0);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn dbscan_fd(
    data: &FdMatrix,
    argvals: &[f64],
    config: &DbscanConfig,
) -> Result<DbscanResult, FdarError> {
    let (n, _m) = dbscan_validate(data, argvals, config)?;
    let dist = try_l2_distance_matrix(data, argvals)?;

    // Standard DBSCAN
    // labels: None = unvisited/noise, Some(c) = cluster c
    let mut labels: Vec<Option<usize>> = vec![None; n];
    let mut visited: Vec<bool> = vec![false; n];
    let mut cluster_id: usize = 0;

    for i in 0..n {
        if visited[i] {
            continue;
        }
        visited[i] = true;

        // Compute eps-neighbourhood of i (excluding i itself)
        let neighbors = dbscan_query_neighbors(&dist, n, i, config.eps);

        // Core-point rule: i + its neighbors must reach min_points
        if neighbors.len() + 1 < config.min_points {
            // Leave as noise for now (may be absorbed as border point later)
            continue;
        }

        // i is a core point — start a new cluster
        labels[i] = Some(cluster_id);
        dbscan_expand_cluster(
            &dist,
            n,
            neighbors,
            config.eps,
            config.min_points,
            cluster_id,
            &mut labels,
            &mut visited,
        );
        cluster_id += 1;
    }

    let n_clusters = cluster_id;
    let n_noise = labels.iter().filter(|l| l.is_none()).count();

    Ok(DbscanResult {
        cluster: labels,
        n_clusters,
        n_noise,
        distances: dist,
    })
}

/// Validate inputs for `dbscan_fd`; returns `(n, m)` on success.
fn dbscan_validate(
    data: &FdMatrix,
    argvals: &[f64],
    config: &DbscanConfig,
) -> Result<(usize, usize), FdarError> {
    let (n, m) = data.shape();
    if n == 0 || m == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "at least 1 row and 1 column".to_string(),
            actual: format!("{n} rows, {m} columns"),
        });
    }
    if argvals.len() != m {
        return Err(FdarError::InvalidDimension {
            parameter: "argvals",
            expected: format!("{m}"),
            actual: format!("{}", argvals.len()),
        });
    }
    if config.eps <= 0.0 {
        return Err(FdarError::InvalidParameter {
            parameter: "eps",
            message: format!("eps must be > 0, got {}", config.eps),
        });
    }
    if config.min_points == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "min_points",
            message: "min_points must be >= 1".to_string(),
        });
    }
    Ok((n, m))
}

/// Return all indices `j != i` within eps-radius of `i` in the distance matrix.
fn dbscan_query_neighbors(dist: &FdMatrix, n: usize, i: usize, eps: f64) -> Vec<usize> {
    (0..n).filter(|&j| j != i && dist[(i, j)] <= eps).collect()
}

/// BFS expansion of a core point's cluster.
///
/// Mutates `labels` and `visited` in-place, absorbing reachable points into
/// `cluster_id`. `initial_neighbors` is the already-computed neighbourhood of
/// the seed point (i has already been labelled and visited by the caller).
fn dbscan_expand_cluster(
    dist: &FdMatrix,
    n: usize,
    initial_neighbors: Vec<usize>,
    eps: f64,
    min_points: usize,
    cluster_id: usize,
    labels: &mut [Option<usize>],
    visited: &mut [bool],
) {
    let mut queue = initial_neighbors;
    let mut qi = 0;
    while qi < queue.len() {
        let j = queue[qi];
        qi += 1;

        if !visited[j] {
            visited[j] = true;
            let j_neighbors = dbscan_query_neighbors(dist, n, j, eps);
            if j_neighbors.len() + 1 >= min_points {
                // j is also a core point — add its unqueued neighbours
                for nb in j_neighbors {
                    if !queue.contains(&nb) {
                        queue.push(nb);
                    }
                }
            }
        }

        // Absorb j into cluster if not yet assigned
        if labels[j].is_none() {
            labels[j] = Some(cluster_id);
        }
    }
}

// ────────────────────────────────────────────────────────────────────────────
// kCFC: per-cluster FPCA reassignment loop
// ────────────────────────────────────────────────────────────────────────────

/// Configuration for kCFC (k-means-like clustering via Functional Components).
///
/// Each cluster is represented by a per-cluster FPCA model rather than a
/// centroid. A curve is assigned to the cluster whose FPCA basis gives the
/// smallest L2 reconstruction error.
///
/// **Reference:** Chiou & Li (2007), "Functional clustering and identifying
/// substructures of longitudinal data." R baseline: `fdapace::kCFC`.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct KcfcConfig {
    /// Number of clusters (default: 2). Must be ≥ 1 and ≤ n.
    pub k: usize,
    /// Number of per-cluster FPC components to use for reconstruction (default: 3).
    ///
    /// Clamped internally to `min(n_k, m)` where `n_k` is the cluster size.
    pub ncomp: usize,
    /// Maximum number of reassignment iterations (default: 50).
    pub max_iter: usize,
    /// Random seed for k-means++ initialization (default: 42).
    pub seed: u64,
}

impl Default for KcfcConfig {
    fn default() -> Self {
        Self {
            k: 2,
            ncomp: 3,
            max_iter: 50,
            seed: 42,
        }
    }
}

/// Result of kCFC per-cluster FPCA clustering.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct KcfcResult {
    /// Cluster assignment for each curve (0-based, contiguous, length n).
    pub cluster: Vec<usize>,
    /// Per-cluster FPCA models.
    ///
    /// `fpca_models[k]` is `None` if cluster k was empty at convergence.
    pub fpca_models: Vec<Option<FpcaResult>>,
    /// Reconstruction error matrix (n × k).
    ///
    /// `reconstruction_errors[(i, k)]` is the L2 squared reconstruction error
    /// of curve i against cluster k's FPCA model.
    pub reconstruction_errors: FdMatrix,
    /// Number of iterations performed.
    pub iterations: usize,
    /// Whether the algorithm converged (no label changes in the last iteration).
    pub converged: bool,
}

/// Cluster functional data using per-cluster FPCA reconstruction errors (kCFC).
///
/// Initialises with k-means++ hard labels, then iterates: fit a per-cluster
/// FPCA model for each cluster, compute the reconstruction error of every
/// curve against every cluster's model, and reassign each curve to the cluster
/// with the smallest error. Repeats until convergence or `config.max_iter`.
///
/// # Arguments
///
/// * `data` — Functional data matrix (n × m, column-major).
/// * `argvals` — Evaluation grid (length m).
/// * `config` — Algorithm parameters; see [`KcfcConfig`].
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `n == 0`, `m == 0`, or
/// `argvals.len() != m`.  Returns [`FdarError::InvalidParameter`] if
/// `config.k == 0` or `config.k > n`, a value is NaN or infinite, or `argvals` is not increasing or
/// repeats a point so that it has no valid integration weights.
///
/// # Examples
///
/// ```
/// use fdars_core::clustering_advanced::{kcfc_cluster, KcfcConfig};
/// use fdars_core::matrix::FdMatrix;
/// use std::f64::consts::PI;
///
/// let m = 30;
/// let n = 20;  // 10 per cluster
/// let t: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
/// let mut col_major = vec![0.0_f64; n * m];
/// for i in 0..10 {
///     for (j, &tj) in t.iter().enumerate() {
///         col_major[i + j * n] = (2.0 * PI * tj).sin();
///     }
/// }
/// for i in 10..20 {
///     for (j, &tj) in t.iter().enumerate() {
///         col_major[i + j * n] = (2.0 * PI * tj).cos() + 5.0;
///     }
/// }
/// let data = FdMatrix::from_column_major(col_major, n, m).unwrap();
///
/// let mut cfg = KcfcConfig::default();
/// cfg.k = 2;
/// cfg.ncomp = 2;
/// let result = kcfc_cluster(&data, &t, &cfg).unwrap();
/// assert_eq!(result.cluster.len(), n);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn kcfc_cluster(
    data: &FdMatrix,
    argvals: &[f64],
    config: &KcfcConfig,
) -> Result<KcfcResult, FdarError> {
    let (n, m) = kcfc_validate(data, argvals, config)?;
    let k = config.k;
    let weights = fpca_weights(argvals);

    // ── k-means++ initialisation over raw row curves ──────────────────────
    let row_major = data.to_row_major(); // n * m, row-major buffer
    let mut rng = StdRng::seed_from_u64(config.seed);
    let center_indices = kcfc_kmeans_pp_init(&row_major, n, m, k, &weights, &mut rng);

    // Initial assignment: assign each curve to nearest center
    let mut cluster: Vec<usize> = (0..n)
        .map(|i| {
            center_indices
                .iter()
                .enumerate()
                .min_by(|(_, &c1), (_, &c2)| {
                    let d1 = l2_dist_rowmajor(&row_major, i, c1, m, &weights);
                    let d2 = l2_dist_rowmajor(&row_major, i, c2, m, &weights);
                    d1.partial_cmp(&d2).unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(ki, _)| ki)
                .unwrap_or(0)
        })
        .collect();

    // ── Reassignment loop ─────────────────────────────────────────────────
    let mut fpca_models: Vec<Option<FpcaResult>> = vec![None; k];
    let mut converged = false;
    let mut iterations = 0;

    for _iter in 0..config.max_iter {
        iterations += 1;

        // ── Fit per-cluster FPCA models ───────────────────────────────────
        for ki in 0..k {
            if let Some(fpca) = kcfc_fit_cluster_fpca(data, &cluster, ki, config.ncomp, argvals, m)?
            {
                fpca_models[ki] = Some(fpca);
            }
            // None: empty or degenerate cluster — keep prior model
        }

        // ── Compute reconstruction errors for all curves vs all clusters ──
        let reconstruction_errors =
            kcfc_reconstruction_errors(data, &fpca_models, &weights, n, m, k)?;

        // ── Reassign each curve to the cluster with minimum error ─────────
        let changed = kcfc_reassign(&reconstruction_errors, &mut cluster, n, k);

        if !changed {
            converged = true;
            // `fpca_models` and `weights` are unchanged since `reconstruction_errors`
            // was computed above (`kcfc_reassign` only mutates `cluster`), so the
            // errors are identical — reuse them instead of recomputing.
            return Ok(KcfcResult {
                cluster,
                fpca_models,
                reconstruction_errors,
                iterations,
                converged,
            });
        }
    }

    // Build final reconstruction errors after the last iteration
    let reconstruction_errors = kcfc_reconstruction_errors(data, &fpca_models, &weights, n, m, k)?;

    Ok(KcfcResult {
        cluster,
        fpca_models,
        reconstruction_errors,
        iterations,
        converged,
    })
}

/// Validate inputs for `kcfc_cluster`; returns `(n, m)` on success.
fn kcfc_validate(
    data: &FdMatrix,
    argvals: &[f64],
    config: &KcfcConfig,
) -> Result<(usize, usize), FdarError> {
    let (n, m) = data.shape();
    if n == 0 || m == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "at least 1 row and 1 column".to_string(),
            actual: format!("{n} rows, {m} columns"),
        });
    }
    if argvals.len() != m {
        return Err(FdarError::InvalidDimension {
            parameter: "argvals",
            expected: format!("{m}"),
            actual: format!("{}", argvals.len()),
        });
    }
    if config.k == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "k",
            message: "k must be >= 1".to_string(),
        });
    }
    if config.k > n {
        return Err(FdarError::InvalidParameter {
            parameter: "k",
            message: format!("k={} exceeds number of curves n={}", config.k, n),
        });
    }
    if config.ncomp == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "ncomp",
            message: "ncomp must be >= 1".to_string(),
        });
    }
    // Failed cluster FPCAs are skipped, so non-finite input must be caught here.
    crate::linalg::check_finite_input(data.as_slice(), "data")?;
    crate::grid::validate_norm_grid(argvals, m, "argvals")?;
    Ok((n, m))
}

/// K-means++ D-squared initialisation over raw row curves (weighted L2 distance).
///
/// Distinct from `funfem_kmeans_pp_init`: uses Simpson weights (not uniform)
/// because the distance is over raw curves, not score-space Euclidean.
/// Draws from `rng` in the same order and count as the original inline code —
/// RNG sequence is byte-identical to preserve seeded cluster assignments.
fn kcfc_kmeans_pp_init(
    row_major: &[f64],
    n: usize,
    m: usize,
    k: usize,
    weights: &[f64],
    rng: &mut StdRng,
) -> Vec<usize> {
    // Select first center uniformly
    let mut center_indices: Vec<usize> = Vec::with_capacity(k);
    center_indices.push(rng.gen_range(0..n));

    // Maintain min-distance-squared to nearest chosen center
    let mut min_dist_sq: Vec<f64> = (0..n)
        .map(|i| {
            let c0 = center_indices[0];
            let d = l2_dist_rowmajor(row_major, i, c0, m, weights);
            d * d
        })
        .collect();

    while center_indices.len() < k {
        // Sample proportional to D^2
        let total: f64 = min_dist_sq.iter().sum();
        let chosen = if total <= 0.0 {
            rng.gen_range(0..n)
        } else {
            let r = rng.gen::<f64>() * total;
            let mut cumsum = 0.0;
            let mut sel = n - 1;
            for (i, &d) in min_dist_sq.iter().enumerate() {
                cumsum += d;
                if cumsum >= r {
                    sel = i;
                    break;
                }
            }
            sel
        };
        center_indices.push(chosen);

        // Update min_dist_sq with distance to new center
        for i in 0..n {
            let d = l2_dist_rowmajor(row_major, i, chosen, m, weights);
            let d2 = d * d;
            if d2 < min_dist_sq[i] {
                min_dist_sq[i] = d2;
            }
        }
    }
    center_indices
}

/// Fit per-cluster FPCA for cluster `ki`; returns `Some(FpcaResult)` or
/// `None` for an empty or degenerate cluster (caller keeps the prior model).
fn kcfc_fit_cluster_fpca(
    data: &FdMatrix,
    cluster: &[usize],
    ki: usize,
    ncomp: usize,
    argvals: &[f64],
    m: usize,
) -> Result<Option<FpcaResult>, FdarError> {
    let member_indices: Vec<usize> = (0..cluster.len()).filter(|&i| cluster[i] == ki).collect();

    if member_indices.is_empty() {
        // Keep previous model (or None on first iteration)
        return Ok(None);
    }

    // Gather member rows into a (n_k x m) FdMatrix
    let n_k = member_indices.len();
    let mut col_major_k = vec![0.0_f64; n_k * m];
    for (row_in_k, &orig_i) in member_indices.iter().enumerate() {
        for j in 0..m {
            col_major_k[row_in_k + j * n_k] = data[(orig_i, j)];
        }
    }
    let data_k = FdMatrix::from_column_major(col_major_k, n_k, m)?;

    // Fit FPCA (ncomp clamped internally to min(n_k, m))
    match fdata_to_pc(&data_k, ncomp, argvals) {
        Ok(fpca) => Ok(Some(fpca)),
        Err(_) => Ok(None), // Degenerate cluster; caller keeps prior model
    }
}

/// Compute the n×k reconstruction-error matrix for all curves vs all clusters.
///
/// `reconstruction_errors[(i, ki)]` is the L2² reconstruction error of curve i
/// against cluster ki's FPCA model (Simpson-weighted; `f64::INFINITY` for None).
fn kcfc_reconstruction_errors(
    data: &FdMatrix,
    fpca_models: &[Option<FpcaResult>],
    weights: &[f64],
    n: usize,
    m: usize,
    k: usize,
) -> Result<FdMatrix, FdarError> {
    let mut reconstruction_errors = FdMatrix::zeros(n, k);
    for i in 0..n {
        let curve_row = data.row(i);
        let curve_mat = FdMatrix::from_slice(&curve_row, 1, m)?;

        for ki in 0..k {
            let err = match &fpca_models[ki] {
                None => f64::INFINITY,
                Some(fpca) => {
                    let ncomp_eff = fpca.rotation.ncols();
                    match fpca.project(&curve_mat) {
                        Ok(scores) => match fpca.reconstruct(&scores, ncomp_eff) {
                            Ok(recon) => {
                                // L2^2 reconstruction error with Simpson weights
                                let mut err_sq = 0.0;
                                for j in 0..m {
                                    let diff = curve_row[j] - recon[(0, j)];
                                    err_sq += diff * diff * weights[j];
                                }
                                err_sq
                            }
                            Err(_) => f64::INFINITY,
                        },
                        Err(_) => f64::INFINITY,
                    }
                }
            };
            reconstruction_errors[(i, ki)] = err;
        }
    }
    Ok(reconstruction_errors)
}

/// Reassign each curve to the cluster with minimum reconstruction error.
///
/// Returns `true` if any assignment changed (algorithm should continue),
/// `false` if all assignments are stable (convergence).
fn kcfc_reassign(
    reconstruction_errors: &FdMatrix,
    cluster: &mut [usize],
    n: usize,
    k: usize,
) -> bool {
    let mut changed = false;
    for i in 0..n {
        let best_k = (0..k)
            .min_by(|&a, &b| {
                reconstruction_errors[(i, a)]
                    .partial_cmp(&reconstruction_errors[(i, b)])
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(0);
        if cluster[i] != best_k {
            cluster[i] = best_k;
            changed = true;
        }
    }
    changed
}

// ────────────────────────────────────────────────────────────────────────────
// funFEM: Discriminative-subspace (Fisher-EM) functional clustering
// ────────────────────────────────────────────────────────────────────────────

/// Configuration for funFEM discriminative-subspace clustering.
///
/// funFEM applies the Fisher-EM algorithm to functional data: it first extracts
/// global FPC scores via [`fdata_to_pc`],
/// then alternates between finding a discriminative subspace (maximising
/// between-class vs within-class scatter) and running a GMM E/M step in that
/// subspace.
///
/// ## Divergence from R `funFEM`
///
/// This is a simplified Fisher-EM implementation. The discriminative subspace is
/// found by computing W\_soft^{-1} B\_soft via Cholesky inversion followed by
/// an SVD (instead of a proper generalized-eigenvalue solver), because no
/// generalized-eigenvalue crate is used. The multi-pass outer loop re-estimates
/// the subspace at each iteration. This diverges from the iterative schedule in
/// the original paper (Bouveyron & Brunet, 2014) but gives practical cluster
/// recovery on well-separated functional data.
///
/// ## Example
///
/// ```
/// use fdars_core::clustering_advanced::{funfem_cluster, FunFemConfig};
/// use fdars_core::matrix::FdMatrix;
/// use std::f64::consts::PI;
///
/// let m = 30;
/// let n = 12;
/// let t: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
/// let mut col_major = vec![0.0_f64; n * m];
/// for i in 0..6 {
///     for (j, &tj) in t.iter().enumerate() {
///         col_major[i + j * n] = (2.0 * PI * tj).sin();
///     }
/// }
/// for i in 6..12 {
///     for (j, &tj) in t.iter().enumerate() {
///         col_major[i + j * n] = (2.0 * PI * tj).sin() + 5.0;
///     }
/// }
/// let data = FdMatrix::from_column_major(col_major, n, m).unwrap();
///
/// let mut cfg = FunFemConfig::default();
/// cfg.k = 2;
/// cfg.ncomp = 4;
/// let result = funfem_cluster(&data, &t, &cfg).unwrap();
/// assert_eq!(result.cluster.len(), n);
/// ```
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct FunFemConfig {
    /// Number of clusters (default: 2). Must be ≥ 1 and ≤ n.
    pub k: usize,
    /// Number of global FPC components for the score space (default: 10).
    /// Clamped internally to `min(n, m)`.
    pub ncomp: usize,
    /// Discriminative subspace dimension (default: 0 = auto = min(k-1, ncomp_eff)).
    /// Clamped to `ncomp_eff` if larger.
    pub p_disc: usize,
    /// Maximum outer Fisher-EM iterations (default: 50).
    pub max_iter: usize,
    /// Log-likelihood convergence tolerance (default: 1e-6).
    pub tol: f64,
    /// Random seed for k-means++ initialization (default: 42).
    pub seed: u64,
}

impl Default for FunFemConfig {
    fn default() -> Self {
        Self {
            k: 2,
            ncomp: 10,
            p_disc: 0,
            max_iter: 50,
            tol: 1e-6,
            seed: 42,
        }
    }
}

/// Result of funFEM discriminative-subspace clustering.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct FunFemResult {
    /// Cluster assignment for each curve (0-based, contiguous, length n).
    pub cluster: Vec<usize>,
    /// Soft membership matrix (n × k).
    pub membership: FdMatrix,
    /// Discriminative directions (ncomp_eff × p_disc_eff).
    pub disc_subspace: FdMatrix,
    /// Final log-likelihood.
    pub log_likelihood: f64,
    /// Number of outer iterations performed.
    pub iterations: usize,
    /// Whether the algorithm converged.
    pub converged: bool,
}

/// Cluster functional data using the Fisher-EM discriminative-subspace GMM (funFEM).
///
/// Extracts global FPC scores, then iterates between estimating a discriminative
/// subspace and running a GMM E/M step within it. Returns cluster assignments
/// and the discriminative directions used.
///
/// # Arguments
///
/// * `data` — Functional data matrix (n × m, column-major).
/// * `argvals` — Evaluation grid (length m).
/// * `config` — Algorithm parameters; see [`FunFemConfig`].
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `n == 0`, `m == 0`, or
/// `argvals.len() != m`. Returns [`FdarError::InvalidParameter`] if
/// `config.k == 0`, `config.k > n`, `config.ncomp == 0`, or `argvals` is not increasing or repeats a point
/// so that it has no valid integration weights.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn funfem_cluster(
    data: &FdMatrix,
    argvals: &[f64],
    config: &FunFemConfig,
) -> Result<FunFemResult, FdarError> {
    let (n, m) = funfem_validate(data, argvals, config)?;
    let _ = m; // m used only for validation; FPCA handles it internally
    let k = config.k;

    // Step 1: Global FPC scores via fdata_to_pc (clamps ncomp to min(n,m))
    let fpca = fdata_to_pc(data, config.ncomp, argvals)?;
    // scores: n x ncomp_eff (row-major semantics via FdMatrix indexing)
    let (scores, unit) = scores_in_unit(fpca.scores); // FdMatrix n x ncomp_eff
    let scores = &scores;
    let ncomp_eff = scores.ncols();

    // Effective discriminative dimension
    let p_disc_eff = if config.p_disc == 0 {
        (k - 1).max(1).min(ncomp_eff)
    } else {
        config.p_disc.min(ncomp_eff)
    };

    // Step 2: K-means++ initialization on the score rows
    let row_major_scores = scores.to_row_major(); // n * ncomp_eff
    let mut rng = StdRng::seed_from_u64(config.seed);
    let center_indices = funfem_kmeans_pp_init(&row_major_scores, n, ncomp_eff, k, &mut rng);

    // Initial hard labels from nearest center
    let weights_uniform = vec![1.0; ncomp_eff]; // uniform weight for Euclidean distance in score space
    let mut cluster: Vec<usize> = (0..n)
        .map(|i| {
            center_indices
                .iter()
                .enumerate()
                .min_by(|(_, &c1), (_, &c2)| {
                    let d1 =
                        l2_dist_rowmajor(&row_major_scores, i, c1, ncomp_eff, &weights_uniform);
                    let d2 =
                        l2_dist_rowmajor(&row_major_scores, i, c2, ncomp_eff, &weights_uniform);
                    d1.partial_cmp(&d2).unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(ki, _)| ki)
                .unwrap_or(0)
        })
        .collect();

    // Initial uniform cluster weights and diagonal covariances in score space
    let mut pi: Vec<f64> = vec![1.0 / k as f64; k];
    // Per-cluster means in score space (ncomp_eff-dim)
    let mut mu_k: Vec<Vec<f64>> = vec![vec![0.0; ncomp_eff]; k];
    // Per-cluster diagonal variance in score space
    let mut sigma_k: Vec<Vec<f64>> = vec![vec![1.0; ncomp_eff]; k];

    // Initialize mu_k from initial assignment
    update_gmm_params_from_hard(
        &row_major_scores,
        &cluster,
        k,
        ncomp_eff,
        &mut pi,
        &mut mu_k,
        &mut sigma_k,
    );

    // Discriminative subspace directions (ncomp_eff x p_disc_eff) — identity init
    let mut disc_dirs: Vec<f64> = {
        let mut v = vec![0.0_f64; ncomp_eff * p_disc_eff];
        for d in 0..p_disc_eff {
            if d < ncomp_eff {
                v[d + d * ncomp_eff] = 1.0; // column d = e_d
            }
        }
        v
    };

    let mut prev_ll = f64::NEG_INFINITY;
    // Initialize responsibilities from hard cluster assignment
    let mut resp = vec![0.0_f64; n * k];
    for i in 0..n {
        let ki = cluster[i].min(k - 1);
        resp[i * k + ki] = 1.0;
    }
    let mut converged = false;
    let mut iterations = 0;

    for _iter in 0..config.max_iter {
        iterations += 1;

        // ── Project scores onto current discriminative subspace ───────────
        let proj_scores = funfem_project_scores(scores, &disc_dirs, n, ncomp_eff, p_disc_eff);

        // ── GMM in projected subspace: per-cluster mean and diag variance ─
        let (mu_disc, var_disc, n_k_soft) =
            funfem_gmm_disc_stats(&proj_scores, &resp, n, k, p_disc_eff);

        // ── E-step: compute log-responsibilities in projected space ────────
        let (new_resp, ll) =
            funfem_e_step(&proj_scores, &mu_disc, &var_disc, &pi, n, k, p_disc_eff);
        resp = new_resp;

        // ── Update pi from responsibilities and derive hard assignments ──────
        let (n_k_new, new_cluster) = funfem_update_pi_and_cluster(&resp, n, k, &mut pi);
        cluster = new_cluster;

        // Update score-space params for next subspace computation
        update_gmm_params_from_soft(
            &row_major_scores,
            &resp,
            k,
            ncomp_eff,
            n,
            &mut pi,
            &mut mu_k,
            &mut sigma_k,
        );

        // ── Fisher-EM discriminative subspace update ───────────────────────
        if let Some(new_dirs) = funfem_subspace_update(
            &row_major_scores,
            &resp,
            &mu_k,
            &n_k_new,
            &n_k_soft,
            n,
            ncomp_eff,
            k,
            p_disc_eff,
        ) {
            disc_dirs = new_dirs;
        }

        // Convergence check
        let delta = (ll - prev_ll).abs();
        prev_ll = ll;
        if _iter > 0 && delta < config.tol {
            converged = true;
            break;
        }
    }

    // Build membership FdMatrix (n x k)
    let mut membership_data = vec![0.0_f64; n * k];
    for i in 0..n {
        for ki in 0..k {
            // column-major: membership[(i, ki)] = membership_data[i + ki*n]
            membership_data[i + ki * n] = resp[i * k + ki];
        }
    }
    let membership = FdMatrix::from_column_major(membership_data, n, k)?;

    // Build disc_subspace FdMatrix (ncomp_eff x p_disc_eff)
    // disc_dirs is already ncomp_eff x p_disc_eff column-major
    let disc_subspace = FdMatrix::from_column_major(disc_dirs, ncomp_eff, p_disc_eff)?;

    Ok(FunFemResult {
        cluster,
        membership,
        disc_subspace,
        // The density of the scores in their own units.
        log_likelihood: if unit < 1.0 {
            prev_ll - (n * p_disc_eff) as f64 * unit.ln()
        } else {
            prev_ll
        },
        iterations,
        converged,
    })
}

/// The scores divided by the size of the first component if this is below 0.1, and the divisor (otherwise
/// 1), so that the lower limits of the variances (1e-8) do not matter for small curves.
fn scores_in_unit(mut scores: FdMatrix) -> (FdMatrix, f64) {
    let mean_square = scores.column(0).iter().map(|s| s * s).sum::<f64>() / scores.nrows() as f64;
    let unit = small_unit(mean_square).sqrt();
    if unit < 1.0 {
        for s in scores.as_mut_slice() {
            *s /= unit;
        }
    }
    (scores, unit)
}

/// Update mixture weights `pi` from soft responsibilities and derive hard cluster labels.
///
/// Returns `(n_k_new, cluster)` where `n_k_new[ki]` is the effective soft count for
/// cluster `ki` and `cluster[i]` is the index of the highest-responsibility cluster
/// for curve `i`. Mutates `pi` in-place (normalized, floored at 1e-300).
fn funfem_update_pi_and_cluster(
    resp: &[f64],
    n: usize,
    k: usize,
    pi: &mut [f64],
) -> (Vec<f64>, Vec<usize>) {
    let mut n_k_new = vec![0.0_f64; k];
    for i in 0..n {
        for ki in 0..k {
            n_k_new[ki] += resp[i * k + ki];
        }
    }
    let n_total: f64 = n_k_new.iter().sum();
    for ki in 0..k {
        pi[ki] = (n_k_new[ki] / n_total).max(1e-300);
    }
    let cluster = (0..n)
        .map(|i| {
            (0..k)
                .max_by(|&a, &b| {
                    resp[i * k + a]
                        .partial_cmp(&resp[i * k + b])
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .unwrap_or(0)
        })
        .collect();
    (n_k_new, cluster)
}

/// Validate inputs for `funfem_cluster`; returns `(n, m)` on success.
fn funfem_validate(
    data: &FdMatrix,
    argvals: &[f64],
    config: &FunFemConfig,
) -> Result<(usize, usize), FdarError> {
    let (n, m) = data.shape();
    if n == 0 || m == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "at least 1 row and 1 column".to_string(),
            actual: format!("{n} rows, {m} columns"),
        });
    }
    if argvals.len() != m {
        return Err(FdarError::InvalidDimension {
            parameter: "argvals",
            expected: format!("{m}"),
            actual: format!("{}", argvals.len()),
        });
    }
    if config.k == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "k",
            message: "k must be >= 1".to_string(),
        });
    }
    if config.k > n {
        return Err(FdarError::InvalidParameter {
            parameter: "k",
            message: format!("k={} exceeds number of curves n={}", config.k, n),
        });
    }
    if config.ncomp == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "ncomp",
            message: "ncomp must be >= 1".to_string(),
        });
    }
    crate::grid::validate_norm_grid(argvals, m, "argvals")?;
    Ok((n, m))
}

/// K-means++ D-squared initialisation in score space (uniform/Euclidean weights).
///
/// Draws from `rng` in the same order and count as the original inline code —
/// RNG sequence is byte-identical to preserve seeded cluster assignments.
fn funfem_kmeans_pp_init(
    row_major_scores: &[f64],
    n: usize,
    ncomp_eff: usize,
    k: usize,
    rng: &mut StdRng,
) -> Vec<usize> {
    let weights_uniform = vec![1.0; ncomp_eff]; // uniform weight for Euclidean distance in score space
    let mut center_indices: Vec<usize> = Vec::with_capacity(k);
    center_indices.push(rng.gen_range(0..n));
    let mut min_dist_sq: Vec<f64> = (0..n)
        .map(|i| {
            let c0 = center_indices[0];
            let d = l2_dist_rowmajor(row_major_scores, i, c0, ncomp_eff, &weights_uniform);
            d * d
        })
        .collect();
    while center_indices.len() < k {
        let total: f64 = min_dist_sq.iter().sum();
        let chosen = if total <= 0.0 {
            rng.gen_range(0..n)
        } else {
            let r = rng.gen::<f64>() * total;
            let mut cumsum = 0.0;
            let mut sel = n - 1;
            for (i, &d) in min_dist_sq.iter().enumerate() {
                cumsum += d;
                if cumsum >= r {
                    sel = i;
                    break;
                }
            }
            sel
        };
        center_indices.push(chosen);
        for i in 0..n {
            let d = l2_dist_rowmajor(row_major_scores, i, chosen, ncomp_eff, &weights_uniform);
            let d2 = d * d;
            if d2 < min_dist_sq[i] {
                min_dist_sq[i] = d2;
            }
        }
    }
    center_indices
}

/// Project FPC scores onto the discriminative subspace.
///
/// Returns a flat `n × p_disc_eff` row-major buffer where
/// `proj_scores[i * p_disc_eff + d] = Σ_j scores[(i,j)] * disc_dirs[j + d*ncomp_eff]`.
///
/// `disc_dirs` is `ncomp_eff × p_disc_eff` column-major:
/// element `(j, d)` is at index `j + d * ncomp_eff`.
fn funfem_project_scores(
    scores: &FdMatrix,
    disc_dirs: &[f64],
    n: usize,
    ncomp_eff: usize,
    p_disc_eff: usize,
) -> Vec<f64> {
    // column-major: element (i,j) at i + j*nrows (FdMatrix convention)
    let mut proj_scores = vec![0.0_f64; n * p_disc_eff]; // n x p_disc_eff row-major
    for i in 0..n {
        for d in 0..p_disc_eff {
            let mut val = 0.0;
            for j in 0..ncomp_eff {
                val += scores[(i, j)] * disc_dirs[j + d * ncomp_eff];
            }
            proj_scores[i * p_disc_eff + d] = val;
        }
    }
    proj_scores
}

/// Compute soft cluster means and diagonal variances in the projected subspace.
///
/// Returns `(mu_disc, var_disc, n_k_soft)` where
/// `mu_disc[ki][d]` is the responsibility-weighted mean,
/// `var_disc[ki][d]` is the responsibility-weighted variance (floored at 1e-8),
/// and `n_k_soft[ki]` is the effective cluster size.
fn funfem_gmm_disc_stats(
    proj_scores: &[f64],
    resp: &[f64],
    n: usize,
    k: usize,
    p_disc_eff: usize,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<f64>) {
    let mut mu_disc: Vec<Vec<f64>> = vec![vec![0.0; p_disc_eff]; k];
    let mut n_k_soft: Vec<f64> = vec![0.0; k];
    for i in 0..n {
        for ki in 0..k {
            let r = resp[i * k + ki];
            n_k_soft[ki] += r;
            for d in 0..p_disc_eff {
                mu_disc[ki][d] += r * proj_scores[i * p_disc_eff + d];
            }
        }
    }
    for ki in 0..k {
        if n_k_soft[ki] > 1e-10 {
            for d in 0..p_disc_eff {
                mu_disc[ki][d] /= n_k_soft[ki];
            }
        }
    }

    // Per-cluster diagonal variance in projected space
    let mut var_disc: Vec<Vec<f64>> = vec![vec![1.0; p_disc_eff]; k];
    for ki in 0..k {
        if n_k_soft[ki] > 1e-10 {
            for d in 0..p_disc_eff {
                let mut v = 0.0;
                for i in 0..n {
                    let diff = proj_scores[i * p_disc_eff + d] - mu_disc[ki][d];
                    v += resp[i * k + ki] * diff * diff;
                }
                var_disc[ki][d] = (v / n_k_soft[ki]).max(1e-8);
            }
        }
    }
    (mu_disc, var_disc, n_k_soft)
}

/// Log-sum-exp E-step in the projected subspace.
///
/// Returns `(resp, ll)` where `resp` is a flat `n×k` row-major responsibility
/// matrix (exponentiated, floored at 1e-300) and `ll` is the log-likelihood.
fn funfem_e_step(
    proj_scores: &[f64],
    mu_disc: &[Vec<f64>],
    var_disc: &[Vec<f64>],
    pi: &[f64],
    n: usize,
    k: usize,
    p_disc_eff: usize,
) -> (Vec<f64>, f64) {
    let mut log_resp = vec![0.0_f64; n * k];
    let mut ll = 0.0;
    for i in 0..n {
        let mut log_components = vec![0.0_f64; k];
        for ki in 0..k {
            let log_pi = if pi[ki] > 1e-300 { pi[ki].ln() } else { -700.0 };
            let mut log_lik = log_pi;
            for d in 0..p_disc_eff {
                let diff = proj_scores[i * p_disc_eff + d] - mu_disc[ki][d];
                let var = var_disc[ki][d];
                log_lik -= 0.5 * (var.ln() + diff * diff / var);
            }
            log_lik -= 0.5 * (p_disc_eff as f64) * std::f64::consts::TAU.ln();
            log_components[ki] = log_lik;
        }
        // Log-sum-exp normalization
        let log_sum = log_sum_exp(&log_components);
        ll += log_sum;
        for ki in 0..k {
            log_resp[i * k + ki] = log_components[ki] - log_sum;
        }
    }

    // Exponentiate
    let mut resp = vec![0.0_f64; n * k];
    for i in 0..n {
        for ki in 0..k {
            resp[i * k + ki] = log_resp[i * k + ki].exp().max(1e-300);
        }
    }
    (resp, ll)
}

/// Fisher-EM discriminative subspace update (between/within scatter + Cholesky + SVD).
///
/// Returns `Some(new_disc_dirs)` (column-major `ncomp_eff × p_disc_eff`) when the
/// Cholesky factorisation of W_soft succeeds, or `None` to keep the previous
/// directions (identity fallback on Cholesky failure or a non-finite `W⁻¹B`).
#[allow(clippy::too_many_arguments)]
fn funfem_subspace_update(
    row_major_scores: &[f64],
    resp: &[f64],
    mu_k: &[Vec<f64>],
    n_k_new: &[f64],
    _n_k_soft: &[f64],
    n: usize,
    ncomp_eff: usize,
    k: usize,
    p_disc_eff: usize,
) -> Option<Vec<f64>> {
    // Compute between-scatter B_soft and within-scatter W_soft in score space
    let global_mean: Vec<f64> = (0..ncomp_eff)
        .map(|j| {
            (0..n)
                .map(|i| row_major_scores[i * ncomp_eff + j])
                .sum::<f64>()
                / n as f64
        })
        .collect();

    let mut b_soft = vec![0.0_f64; ncomp_eff * ncomp_eff]; // ncomp_eff x ncomp_eff row-major
    let mut w_soft = vec![0.0_f64; ncomp_eff * ncomp_eff];

    // Between-scatter: sum_k n_k (mu_k - mu_global)(mu_k - mu_global)^T
    for ki in 0..k {
        let nk = n_k_new[ki].max(1.0);
        for j in 0..ncomp_eff {
            for l in 0..ncomp_eff {
                b_soft[j * ncomp_eff + l] +=
                    nk * (mu_k[ki][j] - global_mean[j]) * (mu_k[ki][l] - global_mean[l]);
            }
        }
    }

    // Within-scatter: sum_i sum_k r_{ik} (x_i - mu_k)(x_i - mu_k)^T
    for i in 0..n {
        for ki in 0..k {
            let r = resp[i * k + ki];
            for j in 0..ncomp_eff {
                let dj = row_major_scores[i * ncomp_eff + j] - mu_k[ki][j];
                for l in 0..ncomp_eff {
                    let dl = row_major_scores[i * ncomp_eff + l] - mu_k[ki][l];
                    w_soft[j * ncomp_eff + l] += r * dj * dl;
                }
            }
        }
    }

    // Add data-scaled regularization floor to W_soft diagonal
    let trace_w: f64 = (0..ncomp_eff)
        .map(|j| w_soft[j * ncomp_eff + j])
        .sum::<f64>();
    let reg_floor = (trace_w / ncomp_eff as f64 * 1e-4).max(1e-8);
    for j in 0..ncomp_eff {
        w_soft[j * ncomp_eff + j] += reg_floor;
    }

    // Compute W^{-1} B via Cholesky + SVD: new discriminative directions
    let l_w = crate::linalg::cholesky_factor(&w_soft, ncomp_eff).ok()?;

    // Form W^{-1} B by solving W * X = B column by column
    let mut winv_b = vec![0.0_f64; ncomp_eff * ncomp_eff];
    for col in 0..ncomp_eff {
        let b_col: Vec<f64> = (0..ncomp_eff)
            .map(|r| b_soft[r * ncomp_eff + col])
            .collect();
        let x = crate::linalg::cholesky_forward_back(&l_w, &b_col, ncomp_eff);
        for r in 0..ncomp_eff {
            winv_b[r * ncomp_eff + col] = x[r];
        }
    }

    // SVD of W^{-1}B to get top p_disc_eff directions
    let mat = nalgebra::DMatrix::from_row_slice(ncomp_eff, ncomp_eff, &winv_b);
    let svd = crate::linalg::svd_checked(mat, true, false, "funFEM subspace SVD").ok()?;
    let u = svd.u?;
    // u columns = left singular vectors (ncomp_eff x ncomp_eff)
    // Store top p_disc_eff columns as new disc_dirs (ncomp_eff x p_disc_eff column-major)
    let mut new_dirs = vec![0.0_f64; ncomp_eff * p_disc_eff];
    for d in 0..p_disc_eff {
        for r in 0..ncomp_eff {
            new_dirs[r + d * ncomp_eff] = u[(r, d)];
        }
    }
    Some(new_dirs)
}

/// Update GMM parameters from hard assignments.
fn update_gmm_params_from_hard(
    scores_rm: &[f64],
    cluster: &[usize],
    k: usize,
    d: usize,
    pi: &mut [f64],
    mu_k: &mut [Vec<f64>],
    sigma_k: &mut [Vec<f64>],
) {
    let n = cluster.len();
    let mut counts = vec![0usize; k];
    for &c in cluster {
        if c < k {
            counts[c] += 1;
        }
    }
    for ki in 0..k {
        pi[ki] = (counts[ki] as f64 / n as f64).max(1e-300);
        let (mu, sigma) = gmm_hard_cluster_params(scores_rm, cluster, n, d, ki, counts[ki]);
        mu_k[ki] = mu;
        sigma_k[ki] = sigma;
    }
}

/// Compute the mean and diagonal variance for one cluster from hard assignments.
///
/// Returns `(mu, sigma)` where `mu[j]` is the sample mean and `sigma[j]` is the
/// sample variance (floored at 1e-8) for dimension `j`. If `count == 0`, `mu`
/// is all-zero and `sigma` is all-one (identity fallback). FP-accumulation order
/// is verbatim from the original per-cluster loop in `update_gmm_params_from_hard`.
fn gmm_hard_cluster_params(
    scores_rm: &[f64],
    cluster: &[usize],
    n: usize,
    d: usize,
    ki: usize,
    count: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut mu = vec![0.0_f64; d];
    // Initialize to 0 so that the accumulation below yields Σ(x-μ)²
    // (not 1 + Σ(x-μ)², which was the previous incorrect value).
    let mut sigma = vec![0.0_f64; d];
    for i in 0..n {
        if cluster[i] == ki {
            for j in 0..d {
                mu[j] += scores_rm[i * d + j];
            }
        }
    }
    if count > 0 {
        for j in 0..d {
            mu[j] /= count as f64;
        }
    }
    for i in 0..n {
        if cluster[i] == ki {
            for j in 0..d {
                let diff = scores_rm[i * d + j] - mu[j];
                sigma[j] += diff * diff;
            }
        }
    }
    if count > 1 {
        for j in 0..d {
            sigma[j] = (sigma[j] / count as f64).max(1e-8);
        }
    } else {
        for j in 0..d {
            sigma[j] = 1.0;
        }
    }
    (mu, sigma)
}

/// Update GMM parameters from soft responsibilities.
fn update_gmm_params_from_soft(
    scores_rm: &[f64],
    resp: &[f64],
    k: usize,
    d: usize,
    n: usize,
    pi: &mut [f64],
    mu_k: &mut [Vec<f64>],
    sigma_k: &mut [Vec<f64>],
) {
    let mut n_k = vec![0.0_f64; k];
    for i in 0..n {
        for ki in 0..k {
            n_k[ki] += resp[i * k + ki];
        }
    }
    let total: f64 = n_k.iter().sum();
    for ki in 0..k {
        pi[ki] = (n_k[ki] / total).max(1e-300);
        let (mu, sigma) = gmm_soft_cluster_params(scores_rm, resp, n, d, k, ki, n_k[ki]);
        mu_k[ki] = mu;
        sigma_k[ki] = sigma;
    }
}

/// Compute the mean and diagonal variance for one cluster from soft responsibilities.
///
/// Returns `(mu, sigma)` where `mu[j]` and `sigma[j]` are the responsibility-weighted
/// mean and variance (floored at 1e-8). If `n_ki < 1e-10` returns all-zero mu and
/// all-one sigma (identity fallback). FP-accumulation order verbatim from the original
/// per-cluster loop in `update_gmm_params_from_soft`.
fn gmm_soft_cluster_params(
    scores_rm: &[f64],
    resp: &[f64],
    n: usize,
    d: usize,
    k: usize,
    ki: usize,
    n_ki: f64,
) -> (Vec<f64>, Vec<f64>) {
    let mut mu = vec![0.0_f64; d];
    let mut sigma = vec![1.0_f64; d];
    if n_ki > 1e-10 {
        for i in 0..n {
            let r = resp[i * k + ki];
            for j in 0..d {
                mu[j] += r * scores_rm[i * d + j];
            }
        }
        for j in 0..d {
            mu[j] /= n_ki;
        }
        let mut var_j = vec![0.0_f64; d];
        for i in 0..n {
            let r = resp[i * k + ki];
            for j in 0..d {
                let diff = scores_rm[i * d + j] - mu[j];
                var_j[j] += r * diff * diff;
            }
        }
        for j in 0..d {
            sigma[j] = (var_j[j] / n_ki).max(1e-8);
        }
    }
    (mu, sigma)
}

/// Log-sum-exp of a slice (numerically stable).
fn log_sum_exp(v: &[f64]) -> f64 {
    let max_v = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if max_v == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    max_v + v.iter().map(|&x| (x - max_v).exp()).sum::<f64>().ln()
}

/// Compute L2 distance between two rows in a flat row-major buffer.
///
/// `buf[i * m .. (i+1) * m]` is row `i`.
fn l2_dist_rowmajor(buf: &[f64], i: usize, j: usize, m: usize, weights: &[f64]) -> f64 {
    let mut sq = 0.0;
    for t in 0..m {
        let d = buf[i * m + t] - buf[j * m + t];
        sq += d * d * weights[t];
    }
    sq.sqrt()
}

// ────────────────────────────────────────────────────────────────────────────
// Align-and-cluster: elastic k-means via Karcher-mean templates
// ────────────────────────────────────────────────────────────────────────────

/// Configuration for joint align-and-cluster (elastic k-means).
///
/// Alternates between updating per-cluster template curves (via Karcher mean
/// in the elastic metric) and reassigning each curve to the nearest template
/// by elastic distance. This is the only clusterer in this module that is
/// shape-invariant — it finds clusters based on amplitude shape, not phase.
///
/// **Reference:** Inspired by Sangalli et al. (2010) joint clustering and alignment
/// and the `fdasrvf` elastic k-means variant (Srivastava et al.).
///
/// ## Example
///
/// ```
/// use fdars_core::clustering_advanced::{align_cluster_fd, AlignClusterConfig};
/// use fdars_core::matrix::FdMatrix;
/// use std::f64::consts::PI;
///
/// let m = 25;
/// let n = 10;
/// let t: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
/// let mut col_major = vec![0.0_f64; n * m];
/// for i in 0..5 {
///     for (j, &tj) in t.iter().enumerate() {
///         col_major[i + j * n] = (2.0 * PI * tj).sin();
///     }
/// }
/// for i in 5..10 {
///     for (j, &tj) in t.iter().enumerate() {
///         col_major[i + j * n] = (2.0 * PI * tj).sin() + 5.0;
///     }
/// }
/// let data = FdMatrix::from_column_major(col_major, n, m).unwrap();
///
/// let mut cfg = AlignClusterConfig::default();
/// cfg.k = 2;
/// cfg.max_iter = 10;
/// cfg.karcher_max_iter = 8;
/// let result = align_cluster_fd(&data, &t, &cfg).unwrap();
/// assert_eq!(result.cluster.len(), n);
/// assert_eq!(result.templates.len(), 2);
/// ```
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct AlignClusterConfig {
    /// Number of clusters (default: 2). Must be ≥ 1 and ≤ n.
    pub k: usize,
    /// Maximum number of outer iterations (default: 20).
    pub max_iter: usize,
    /// Random seed for initial template selection (default: 42).
    pub seed: u64,
    /// If `true`, use `amplitude_distance` (shape-invariant); otherwise use
    /// `elastic_distance` (full Fisher-Rao distance including phase). Default: `true`.
    pub use_amplitude_only: bool,
    /// Penalty weight for `elastic_distance` when `use_amplitude_only = false` (default: 0.0).
    pub elastic_lambda: f64,
    /// Maximum inner iterations for Karcher mean (default: 15).
    pub karcher_max_iter: usize,
    /// Convergence tolerance for Karcher mean (default: 1e-4).
    pub karcher_tol: f64,
    /// Warp class used to align curves to the cluster templates (default
    /// [`AlignClusterWarp::Elastic`], the original elastic k-means).
    pub warp_class: AlignClusterWarp,
    /// Metric, domain, bounds and optimiser settings for the linear warp
    /// classes ([`AlignClusterWarp::Shift`] / `Dilation` / `Affine` / `None`);
    /// ignored for `Elastic`. Its `max_iter` is not used (the outer loop uses
    /// [`AlignClusterConfig::max_iter`]); its `tol` is the warp-parameter
    /// convergence tolerance.
    pub linear_config: AffineRegistrationConfig,
}

impl Default for AlignClusterConfig {
    fn default() -> Self {
        Self {
            k: 2,
            max_iter: 20,
            seed: 42,
            use_amplitude_only: true,
            elastic_lambda: 0.0,
            karcher_max_iter: 15,
            karcher_tol: 1e-4,
            warp_class: AlignClusterWarp::Elastic,
            linear_config: AffineRegistrationConfig::default(),
        }
    }
}

/// Warp class of [`align_cluster_fd`] (R `fdacluster::fdakmeans(warping_class = ...)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum AlignClusterWarp {
    /// Elastic (SRSF / Fisher–Rao) alignment with Karcher-mean templates — a
    /// boundary-preserving diffeomorphism class, fdacluster `"bpd"` with
    /// `transformation = "srvf"` (default; original behaviour).
    #[default]
    Elastic,
    /// No warping: k-means under the chosen [`crate::alignment::AffineMetric`] (fdacluster `"none"`).
    None,
    /// Shift `h(t) = t + b` (fdacluster `"shift"`).
    Shift,
    /// Dilation `h(t) = a·t` (fdacluster `"dilation"`).
    Dilation,
    /// Affine `h(t) = a·t + b` (fdacluster `"affine"`).
    Affine,
}

impl AlignClusterWarp {
    fn linear(self) -> Option<LinearWarpClass> {
        match self {
            Self::Elastic => None,
            Self::None => Some(LinearWarpClass::None),
            Self::Shift => Some(LinearWarpClass::Shift),
            Self::Dilation => Some(LinearWarpClass::Dilation),
            Self::Affine => Some(LinearWarpClass::Affine),
        }
    }
}

/// Result of joint align-and-cluster (elastic k-means).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct AlignClusterResult {
    /// Cluster assignment for each curve (0-based, contiguous, length n).
    pub cluster: Vec<usize>,
    /// Per-cluster template curves (k entries, each of length m).
    pub templates: Vec<Vec<f64>>,
    /// Distance matrix (n × k) — `distances[(i, ki)]` is the elastic distance
    /// from curve i to template ki.
    pub distances: FdMatrix,
    /// Number of outer iterations performed.
    pub iterations: usize,
    /// Whether the algorithm converged (no label changes in last iteration;
    /// for linear warp classes also warp changes ≤ `linear_config.tol`).
    pub converged: bool,
    /// Per-curve linear warps `hᵢ(t) = aᵢ·t + bᵢ` to the assigned template
    /// (linear warp classes only; `None` for [`AlignClusterWarp::Elastic`]).
    /// Registered curves: [`crate::alignment::affine_warp_curves`].
    pub affine_warps: Option<AffineWarps>,
}

/// Cluster functional data using elastic k-means with Karcher-mean templates.
///
/// Initialises k templates by random distinct-curve selection, then alternates
/// between reassigning each curve to the nearest template (by elastic distance)
/// and updating each template to the Karcher mean of its cluster members.
/// Empty clusters are reinitialized to a random non-member curve.
///
/// With a linear [`AlignClusterConfig::warp_class`] (`Shift`, `Dilation`,
/// `Affine`, `None`) this is instead the k-means alignment of R
/// `fdacluster::fdakmeans(warping_class, centroid_type = "mean", metric)`:
/// each curve's warp to each template is fitted as in
/// [`crate::alignment::affine_registration`] (`linear_config`), curves are
/// assigned to the template of smallest dissimilarity, the warps are centred
/// within each cluster and the template is the mean of the registered members.
/// Unlike fdacluster, assignment is a plain argmin (no LP minimum cluster size).
///
/// # Arguments
///
/// * `data` — Functional data matrix (n × m, column-major).
/// * `argvals` — Evaluation grid (length m).
/// * `config` — Algorithm parameters; see [`AlignClusterConfig`].
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `n == 0`, `m == 0`, or
/// `argvals.len() != m`. Returns [`FdarError::InvalidParameter`] if
/// `config.k == 0` or `config.k > n`; for linear warp classes also
/// [`FdarError::InvalidParameter`] for non-increasing `argvals` or an invalid
/// `linear_config` (see [`AffineRegistrationConfig::validate`]).
#[must_use = "expensive computation whose result should not be discarded"]
pub fn align_cluster_fd(
    data: &FdMatrix,
    argvals: &[f64],
    config: &AlignClusterConfig,
) -> Result<AlignClusterResult, FdarError> {
    let (n, m) = align_cluster_validate(data, argvals, config)?;
    if let Some(class) = config.warp_class.linear() {
        return align_cluster_linear(data, argvals, config, class);
    }
    let k = config.k;

    // Initialize k templates by seeded random distinct-curve selection.
    let mut rng = StdRng::seed_from_u64(config.seed);
    let mut templates = align_cluster_init_templates(data, n, k, &mut rng);

    let mut cluster: Vec<usize> = vec![0; n];
    let mut distances = FdMatrix::zeros(n, k);
    let mut converged = false;
    let mut iterations = 0;

    for _iter in 0..config.max_iter {
        iterations += 1;

        // ── Reassignment: compute distances + assign to nearest template ──
        let changed = align_cluster_reassign(
            data,
            argvals,
            config,
            n,
            k,
            &templates,
            &mut cluster,
            &mut distances,
        );

        // ── Template update: Karcher mean of cluster members ─────────────
        let template_changed = align_cluster_update_templates(
            data,
            argvals,
            config,
            n,
            m,
            k,
            &cluster,
            &mut templates,
            &mut rng,
        )?;

        // Converge only when no curve moved AND no template was reinit-ed.
        if !changed && !template_changed {
            converged = true;
            break;
        }
    }

    Ok(AlignClusterResult {
        cluster,
        templates,
        distances,
        iterations,
        converged,
        affine_warps: None,
    })
}

/// Validate inputs for `align_cluster_fd`; returns `(n, m)` on success.
fn align_cluster_validate(
    data: &FdMatrix,
    argvals: &[f64],
    config: &AlignClusterConfig,
) -> Result<(usize, usize), FdarError> {
    let (n, m) = data.shape();
    if n == 0 || m == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "at least 1 row and 1 column".to_string(),
            actual: format!("{n} rows, {m} columns"),
        });
    }
    if argvals.len() != m {
        return Err(FdarError::InvalidDimension {
            parameter: "argvals",
            expected: format!("{m}"),
            actual: format!("{}", argvals.len()),
        });
    }
    if config.k == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "k",
            message: "k must be >= 1".to_string(),
        });
    }
    if config.k > n {
        return Err(FdarError::InvalidParameter {
            parameter: "k",
            message: format!("k={} exceeds number of curves n={}", config.k, n),
        });
    }
    Ok((n, m))
}

/// Initialize k templates by seeded Fisher-Yates shuffle and evenly-strided selection.
///
/// Draws from `rng` in the same order as the original inlined initialization code —
/// RNG sequence is byte-identical to preserve seeded template choices.
fn align_cluster_init_templates(
    data: &FdMatrix,
    n: usize,
    k: usize,
    rng: &mut StdRng,
) -> Vec<Vec<f64>> {
    let mut shuffled: Vec<usize> = (0..n).collect();
    // Fisher-Yates shuffle
    for i in (1..n).rev() {
        let j = rng.gen_range(0..=i);
        shuffled.swap(i, j);
    }
    // Pick k evenly-strided indices from the shuffled list for spread
    let step = n / k;
    let template_indices: Vec<usize> = (0..k).map(|ki| shuffled[(ki * step).min(n - 1)]).collect();
    template_indices.iter().map(|&ci| data.row(ci)).collect()
}

/// Compute elastic distances from every curve to every template, then reassign each
/// curve to the nearest template.
///
/// Returns `true` if any assignment changed (algorithm should continue).
fn align_cluster_reassign(
    data: &FdMatrix,
    argvals: &[f64],
    config: &AlignClusterConfig,
    n: usize,
    k: usize,
    templates: &[Vec<f64>],
    cluster: &mut [usize],
    distances: &mut FdMatrix,
) -> bool {
    use crate::alignment::{amplitude_distance, elastic_distance};
    for i in 0..n {
        let curve_i = data.row(i);
        for ki in 0..k {
            let dist = if config.use_amplitude_only {
                amplitude_distance(&curve_i, &templates[ki], argvals, config.elastic_lambda)
            } else {
                elastic_distance(&curve_i, &templates[ki], argvals, config.elastic_lambda)
            };
            distances[(i, ki)] = dist;
        }
    }
    let mut changed = false;
    for i in 0..n {
        let best_k = (0..k)
            .min_by(|&a, &b| {
                distances[(i, a)]
                    .partial_cmp(&distances[(i, b)])
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(0);
        if cluster[i] != best_k {
            cluster[i] = best_k;
            changed = true;
        }
    }
    changed
}

/// Update each cluster template to the Karcher mean of its members.
///
/// Handles empty clusters by reinitializing to a random non-member curve (drawing
/// from `rng` in the same order as the original code). Returns `true` if any
/// template was updated or reinit-ed (signals caller that convergence is not yet safe).
fn align_cluster_update_templates(
    data: &FdMatrix,
    argvals: &[f64],
    config: &AlignClusterConfig,
    n: usize,
    m: usize,
    k: usize,
    cluster: &[usize],
    templates: &mut [Vec<f64>],
    rng: &mut StdRng,
) -> Result<bool, FdarError> {
    use crate::alignment::try_karcher_mean;
    // Track whether any template was changed (including by empty-cluster reinit)
    // so convergence is not declared on the same iteration as a reinit.
    let mut template_changed = false;
    for ki in 0..k {
        let member_indices: Vec<usize> = (0..n).filter(|&i| cluster[i] == ki).collect();
        if member_indices.is_empty() {
            // Empty-cluster fallback: reinit to a random non-member curve
            let non_members: Vec<usize> = (0..n).filter(|&i| cluster[i] != ki).collect();
            if !non_members.is_empty() {
                let rand_idx = rng.gen_range(0..non_members.len());
                templates[ki] = data.row(non_members[rand_idx]);
                template_changed = true;
            }
            // (If somehow all n are in one cluster, keep the old template)
            continue;
        }
        // Gather member rows into (n_k x m) FdMatrix
        let n_k = member_indices.len();
        let mut col_major_k = vec![0.0_f64; n_k * m];
        for (row_in_k, &orig_i) in member_indices.iter().enumerate() {
            for j in 0..m {
                col_major_k[row_in_k + j * n_k] = data[(orig_i, j)];
            }
        }
        let data_k = FdMatrix::from_column_major(col_major_k, n_k, m)?;
        // Karcher mean — returns KarcherMeanResult, template is `.mean` field
        let km = try_karcher_mean(
            &data_k,
            argvals,
            config.karcher_max_iter,
            config.karcher_tol,
            config.elastic_lambda,
        )?;
        templates[ki] = km.mean;
    }
    Ok(template_changed)
}

// ────────────────────────────────────────────────────────────────────────────
// Align-and-cluster with linear (shift / dilation / affine) warps
// ────────────────────────────────────────────────────────────────────────────

/// Fit every curve's warp to every template; `fits[i][ki] = (warp, distance)`.
/// The warm start is the current warp for the assigned cluster, else identity.
fn linear_fit_all(
    curves: &[Vec<f64>],
    argvals: &[f64],
    templates: &[Vec<f64>],
    class: LinearWarpClass,
    lc: &AffineRegistrationConfig,
    cluster: &[usize],
    warps: &[crate::alignment::Warp],
) -> Vec<Vec<(crate::alignment::Warp, f64)>> {
    use crate::alignment::{align_curve_to_template, Warp};
    crate::iter_maybe_parallel!(0..curves.len())
        .map(|i| {
            (0..templates.len())
                .map(|ki| {
                    let start = if cluster[i] == ki {
                        warps[i]
                    } else {
                        Warp::IDENTITY
                    };
                    align_curve_to_template(&curves[i], argvals, &templates[ki], class, lc, start)
                })
                .collect()
        })
        .collect()
}

/// Assign each curve to its nearest template; returns whether any label changed.
fn linear_assign(distances: &FdMatrix, cluster: &mut [usize]) -> bool {
    let (n, k) = distances.shape();
    let mut changed = false;
    for i in 0..n {
        let best = (0..k)
            .min_by(|&a, &b| {
                distances[(i, a)]
                    .partial_cmp(&distances[(i, b)])
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(0);
        if cluster[i] != best {
            cluster[i] = best;
            changed = true;
        }
    }
    changed
}

/// Centre each cluster's warps and set its template to the mean registered
/// member; empty clusters are re-initialised as in the elastic path. Returns
/// whether a template was re-initialised.
fn linear_update_templates(
    curves: &[Vec<f64>],
    argvals: &[f64],
    lc: &AffineRegistrationConfig,
    cluster: &[usize],
    warps: &mut [crate::alignment::Warp],
    templates: &mut [Vec<f64>],
    rng: &mut StdRng,
) -> bool {
    use crate::alignment::{center_warps, mean_template};
    let n = curves.len();
    let mut reinit = false;
    for (ki, template) in templates.iter_mut().enumerate() {
        let members: Vec<usize> = (0..n).filter(|&i| cluster[i] == ki).collect();
        if members.is_empty() {
            let non_members: Vec<usize> = (0..n).filter(|&i| cluster[i] != ki).collect();
            if !non_members.is_empty() {
                let pick = non_members[rng.gen_range(0..non_members.len())];
                *template = curves[pick].clone();
                reinit = true;
            }
            continue;
        }
        if lc.center_warps {
            center_warps(warps, &members);
        }
        *template = mean_template(curves, &members, argvals, warps, lc);
    }
    reinit
}

/// `align_cluster_fd` with a linear warp class (fdacluster k-means alignment).
fn align_cluster_linear(
    data: &FdMatrix,
    argvals: &[f64],
    config: &AlignClusterConfig,
    class: LinearWarpClass,
) -> Result<AlignClusterResult, FdarError> {
    use crate::alignment::{max_warp_change, validate_linear_inputs, Warp};
    let lc = &config.linear_config;
    validate_linear_inputs(data, argvals, class, lc)?;
    let (n, k) = (data.nrows(), config.k);
    let len = argvals[argvals.len() - 1] - argvals[0];
    let mut rng = StdRng::seed_from_u64(config.seed);
    let mut templates = align_cluster_init_templates(data, n, k, &mut rng);
    let curves: Vec<Vec<f64>> = (0..n).map(|i| data.row(i)).collect();

    let mut cluster = vec![0usize; n];
    let mut warps = vec![Warp::IDENTITY; n];
    let mut distances = FdMatrix::zeros(n, k);
    let (mut iterations, mut converged) = (0, false);
    for _ in 0..config.max_iter {
        iterations += 1;
        let fits = linear_fit_all(&curves, argvals, &templates, class, lc, &cluster, &warps);
        for (i, row) in fits.iter().enumerate() {
            for (ki, &(_, d)) in row.iter().enumerate() {
                distances[(i, ki)] = d;
            }
        }
        let changed = linear_assign(&distances, &mut cluster);
        let mut new_warps: Vec<Warp> = (0..n).map(|i| fits[i][cluster[i]].0).collect();
        let reinit = linear_update_templates(
            &curves,
            argvals,
            lc,
            &cluster,
            &mut new_warps,
            &mut templates,
            &mut rng,
        );
        let diff = max_warp_change(&warps, &new_warps, len);
        warps = new_warps;
        if !changed && !reinit && diff <= lc.tol {
            converged = true;
            break;
        }
    }
    Ok(AlignClusterResult {
        cluster,
        templates,
        distances,
        iterations,
        converged,
        affine_warps: Some(AffineWarps {
            dilations: warps.iter().map(|w| w.a).collect(),
            shifts: warps.iter().map(|w| w.b).collect(),
        }),
    })
}

// ────────────────────────────────────────────────────────────────────────────
// Tests
// ────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::{adjusted_rand_index, uniform_grid};
    use std::f64::consts::PI;

    // ── Synthetic data generators ────────────────────────────────────────

    /// Two tight clusters, n_per curves each. Cluster 0: sin wave.
    /// Cluster 1: sin wave shifted up by 5.
    fn two_tight_clusters(n_per: usize, m: usize) -> (FdMatrix, Vec<f64>, Vec<usize>) {
        let t = uniform_grid(m);
        let n = 2 * n_per;
        let mut col_major = vec![0.0_f64; n * m];
        for i in 0..n_per {
            for (j, &tj) in t.iter().enumerate() {
                col_major[i + j * n] = (2.0 * PI * tj).sin();
            }
        }
        for i in 0..n_per {
            for (j, &tj) in t.iter().enumerate() {
                col_major[(i + n_per) + j * n] = (2.0 * PI * tj).sin() + 5.0;
            }
        }
        let labels: Vec<usize> = (0..n).map(|i| if i < n_per { 0 } else { 1 }).collect();
        (
            FdMatrix::from_column_major(col_major, n, m).unwrap(),
            t,
            labels,
        )
    }

    /// 2 tight clusters (n_per each) + 2 far constant-offset outlier curves.
    fn clusters_with_noise(n_per: usize, m: usize) -> (FdMatrix, Vec<f64>) {
        let t = uniform_grid(m);
        let n = 2 * n_per + 2;
        let mut col_major = vec![0.0_f64; n * m];
        // Cluster 0: sin wave
        for i in 0..n_per {
            for (j, &tj) in t.iter().enumerate() {
                col_major[i + j * n] = (2.0 * PI * tj).sin();
            }
        }
        // Cluster 1: sin wave + 5
        for i in 0..n_per {
            for (j, &tj) in t.iter().enumerate() {
                col_major[(i + n_per) + j * n] = (2.0 * PI * tj).sin() + 5.0;
            }
        }
        // Outlier 0: constant 100
        let o0 = 2 * n_per;
        for j in 0..m {
            col_major[o0 + j * n] = 100.0;
        }
        // Outlier 1: constant -100
        let o1 = 2 * n_per + 1;
        for j in 0..m {
            col_major[o1 + j * n] = -100.0;
        }
        (FdMatrix::from_column_major(col_major, n, m).unwrap(), t)
    }

    /// Two well-separated clusters for kCFC testing.
    fn two_separated_clusters(n_per: usize, m: usize) -> (FdMatrix, Vec<f64>, Vec<usize>) {
        let t = uniform_grid(m);
        let n = 2 * n_per;
        let mut col_major = vec![0.0_f64; n * m];
        // Cluster 0: sin waves
        for i in 0..n_per {
            for (j, &tj) in t.iter().enumerate() {
                col_major[i + j * n] = (2.0 * PI * tj).sin() + 0.05 * (i as f64 / n_per as f64);
            }
        }
        // Cluster 1: cos waves shifted up by 8 (very different shape)
        for i in 0..n_per {
            for (j, &tj) in t.iter().enumerate() {
                col_major[(i + n_per) + j * n] =
                    (2.0 * PI * tj).cos() + 8.0 + 0.05 * (i as f64 / n_per as f64);
            }
        }
        let labels: Vec<usize> = (0..n).map(|i| if i < n_per { 0 } else { 1 }).collect();
        (
            FdMatrix::from_column_major(col_major, n, m).unwrap(),
            t,
            labels,
        )
    }

    // ── DBSCAN tests ─────────────────────────────────────────────────────

    #[test]
    fn test_dbscan_core_points() {
        let m = 30;
        let n_per = 5;
        let (data, t, _labels) = two_tight_clusters(n_per, m);
        let result = dbscan_fd(
            &data,
            &t,
            &DbscanConfig {
                eps: 1.0,
                min_points: 2,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(result.n_clusters, 2, "expected 2 clusters");
        assert_eq!(result.n_noise, 0, "expected 0 noise points");
        assert_eq!(result.cluster.len(), 2 * n_per);
    }

    #[test]
    fn test_dbscan_noise_flagging() {
        let m = 30;
        let n_per = 5;
        let (data, t) = clusters_with_noise(n_per, m);
        let result = dbscan_fd(
            &data,
            &t,
            &DbscanConfig {
                eps: 1.5,
                min_points: 2,
                ..Default::default()
            },
        )
        .unwrap();
        // The 2 outlier curves should be noise
        assert_eq!(
            result.n_noise, 2,
            "expected exactly 2 noise points, got {}",
            result.n_noise
        );
        assert_eq!(result.n_clusters, 2, "expected 2 clusters");
        // Verify outlier indices (last 2) are None
        let n = data.nrows();
        assert!(result.cluster[n - 2].is_none(), "outlier 0 should be noise");
        assert!(result.cluster[n - 1].is_none(), "outlier 1 should be noise");
    }

    #[test]
    fn test_dbscan_zero_eps_returns_err() {
        let m = 20;
        let (data, t, _) = two_tight_clusters(5, m);
        assert!(
            dbscan_fd(
                &data,
                &t,
                &DbscanConfig {
                    eps: 0.0,
                    ..Default::default()
                }
            )
            .is_err(),
            "eps=0 should return Err"
        );
    }

    #[test]
    fn test_dbscan_negative_eps_returns_err() {
        let m = 20;
        let (data, t, _) = two_tight_clusters(5, m);
        assert!(
            dbscan_fd(
                &data,
                &t,
                &DbscanConfig {
                    eps: -1.0,
                    ..Default::default()
                }
            )
            .is_err(),
            "eps=-1 should return Err"
        );
    }

    #[test]
    fn test_dbscan_invalid_min_points_zero() {
        let m = 20;
        let (data, t, _) = two_tight_clusters(5, m);
        assert!(
            dbscan_fd(
                &data,
                &t,
                &DbscanConfig {
                    min_points: 0,
                    ..Default::default()
                }
            )
            .is_err(),
            "min_points=0 should return Err"
        );
    }

    #[test]
    fn test_dbscan_empty_data() {
        let data = FdMatrix::zeros(0, 0);
        let t: Vec<f64> = vec![];
        assert!(
            dbscan_fd(&data, &t, &DbscanConfig::default()).is_err(),
            "empty data should return Err"
        );
    }

    #[test]
    fn test_dbscan_mismatched_argvals() {
        let m = 20;
        let (data, _t, _) = two_tight_clusters(5, m);
        let wrong_t = uniform_grid(m + 1);
        assert!(
            dbscan_fd(&data, &wrong_t, &DbscanConfig::default()).is_err(),
            "mismatched argvals should return Err"
        );
    }

    #[test]
    fn test_dbscan_distances_shape() {
        let m = 20;
        let n_per = 4;
        let (data, t, _) = two_tight_clusters(n_per, m);
        let result = dbscan_fd(
            &data,
            &t,
            &DbscanConfig {
                eps: 1.0,
                min_points: 2,
                ..Default::default()
            },
        )
        .unwrap();
        let n = 2 * n_per;
        assert_eq!(
            result.distances.shape(),
            (n, n),
            "distance matrix must be n x n"
        );
    }

    // ── kCFC tests ───────────────────────────────────────────────────────

    #[test]
    fn test_kcfc_recovery() {
        let m = 40;
        let n_per = 10;
        let (data, t, ground_truth) = two_separated_clusters(n_per, m);
        let result = kcfc_cluster(
            &data,
            &t,
            &KcfcConfig {
                k: 2,
                ncomp: 3,
                max_iter: 50,
                seed: 42,
                ..Default::default()
            },
        )
        .unwrap();
        let ari = adjusted_rand_index(&result.cluster, &ground_truth);
        assert!(
            ari >= 0.90,
            "kCFC ARI={ari:.3} should be >= 0.90 on well-separated data"
        );
    }

    #[test]
    fn test_kcfc_errors_ordering() {
        // Curves in cluster 0 should have smaller error against cluster 0's FPCA
        // than against cluster 1's FPCA, and vice versa.
        let m = 40;
        let n_per = 10;
        let (data, t, ground_truth) = two_separated_clusters(n_per, m);
        let result = kcfc_cluster(
            &data,
            &t,
            &KcfcConfig {
                k: 2,
                ncomp: 3,
                max_iter: 50,
                seed: 42,
                ..Default::default()
            },
        )
        .unwrap();

        // Determine which result cluster corresponds to ground truth 0 and 1.
        // Use an explicit lookup instead of arithmetic (1 - gt0_cluster) so the
        // test is not k==2-specific and does not risk wrapping on usize.
        let gt0_cluster = result.cluster[0]; // first curve is in ground truth 0
        let gt1_cluster = result.cluster[n_per]; // first curve in ground truth 1

        let mut correct_ordering = 0;
        let mut total = 0;
        for i in 0..data.nrows() {
            let expected_cluster = if ground_truth[i] == 0 {
                gt0_cluster
            } else {
                gt1_cluster
            };
            // Find the "other" cluster by scanning — avoids k==2-only arithmetic.
            let other_cluster = (0..2).find(|&c| c != expected_cluster).unwrap_or(0);
            let err_own = result.reconstruction_errors[(i, expected_cluster)];
            let err_other = result.reconstruction_errors[(i, other_cluster)];
            if err_own.is_finite() && err_other.is_finite() {
                if err_own < err_other {
                    correct_ordering += 1;
                }
                total += 1;
            }
        }
        // At least 80% should have correct error ordering
        assert!(
            correct_ordering * 10 >= total * 8,
            "only {correct_ordering}/{total} curves had smaller error for their true cluster"
        );
    }

    #[test]
    fn test_kcfc_deterministic() {
        let m = 30;
        let n_per = 8;
        let (data, t, _) = two_separated_clusters(n_per, m);
        let cfg = KcfcConfig {
            k: 2,
            ncomp: 2,
            max_iter: 30,
            seed: 7,
            ..Default::default()
        };
        let r1 = kcfc_cluster(&data, &t, &cfg).unwrap();
        let r2 = kcfc_cluster(&data, &t, &cfg).unwrap();
        assert_eq!(
            r1.cluster, r2.cluster,
            "identical seed must produce identical assignments"
        );
    }

    #[test]
    fn test_kcfc_invalid_k_zero() {
        let m = 20;
        let (data, t, _) = two_tight_clusters(5, m);
        assert!(
            kcfc_cluster(
                &data,
                &t,
                &KcfcConfig {
                    k: 0,
                    ..Default::default()
                }
            )
            .is_err(),
            "k=0 should return Err"
        );
    }

    #[test]
    fn test_kcfc_invalid_k_gt_n() {
        let m = 20;
        let n = 4;
        let (data, t, _) = two_tight_clusters(n / 2, m);
        assert!(
            kcfc_cluster(
                &data,
                &t,
                &KcfcConfig {
                    k: n + 1,
                    ..Default::default()
                }
            )
            .is_err(),
            "k>n should return Err"
        );
    }

    #[test]
    fn test_kcfc_empty_data() {
        let data = FdMatrix::zeros(0, 0);
        let t: Vec<f64> = vec![];
        assert!(
            kcfc_cluster(&data, &t, &KcfcConfig::default()).is_err(),
            "empty data should return Err"
        );
    }

    #[test]
    fn test_kcfc_mismatched_argvals() {
        let m = 20;
        let (data, _t, _) = two_tight_clusters(5, m);
        let wrong_t = uniform_grid(m + 3);
        assert!(
            kcfc_cluster(&data, &wrong_t, &KcfcConfig::default()).is_err(),
            "mismatched argvals should return Err"
        );
    }

    #[test]
    fn test_kcfc_result_shapes() {
        let m = 20;
        let n_per = 5;
        let (data, t, _) = two_separated_clusters(n_per, m);
        let n = 2 * n_per;
        let result = kcfc_cluster(
            &data,
            &t,
            &KcfcConfig {
                k: 2,
                ncomp: 2,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(result.cluster.len(), n);
        assert_eq!(result.fpca_models.len(), 2);
        assert_eq!(result.reconstruction_errors.shape(), (n, 2));
    }

    #[test]
    fn test_kcfc_ncomp_zero_returns_err() {
        // ncomp == 0 must be caught at entry rather than silently assigning all
        // curves to cluster 0 (which was the pre-fix behavior when fdata_to_pc
        // returned Err and was swallowed by the degenerate-cluster arm).
        let m = 20;
        let (data, t, _) = two_tight_clusters(5, m);
        let result = kcfc_cluster(
            &data,
            &t,
            &KcfcConfig {
                k: 2,
                ncomp: 0,
                ..Default::default()
            },
        );
        assert!(result.is_err(), "ncomp=0 must return Err, got Ok");
        if let Err(FdarError::InvalidParameter { parameter, .. }) = result {
            assert_eq!(parameter, "ncomp");
        } else {
            panic!("expected InvalidParameter {{ parameter: \"ncomp\" }}");
        }
    }

    // ── funFEM tests ─────────────────────────────────────────────────────────

    #[test]
    fn test_funfem_recovery() {
        let m = 40;
        let n_per = 10;
        let (data, t, ground_truth) = two_separated_clusters(n_per, m);
        let result = funfem_cluster(
            &data,
            &t,
            &FunFemConfig {
                k: 2,
                ncomp: 5,
                p_disc: 1,
                max_iter: 30,
                tol: 1e-5,
                seed: 42,
            },
        )
        .unwrap();
        let ari = adjusted_rand_index(&result.cluster, &ground_truth);
        assert!(
            ari >= 0.90,
            "funFEM ARI={ari:.3} should be >= 0.90 on well-separated data"
        );
    }

    #[test]
    fn test_funfem_deterministic() {
        let m = 30;
        let n_per = 8;
        let (data, t, _) = two_separated_clusters(n_per, m);
        let cfg = FunFemConfig {
            k: 2,
            ncomp: 4,
            p_disc: 1,
            max_iter: 20,
            tol: 1e-5,
            seed: 99,
        };
        let r1 = funfem_cluster(&data, &t, &cfg).unwrap();
        let r2 = funfem_cluster(&data, &t, &cfg).unwrap();
        assert_eq!(
            r1.cluster, r2.cluster,
            "same seed must produce identical assignments"
        );
    }

    #[test]
    fn test_funfem_invalid_k_zero() {
        let m = 20;
        let (data, t, _) = two_tight_clusters(5, m);
        assert!(
            funfem_cluster(
                &data,
                &t,
                &FunFemConfig {
                    k: 0,
                    ..FunFemConfig::default()
                }
            )
            .is_err(),
            "k=0 must return Err"
        );
    }

    #[test]
    fn test_funfem_invalid_k_gt_n() {
        let m = 20;
        let (data, t, _) = two_tight_clusters(3, m);
        assert!(
            funfem_cluster(
                &data,
                &t,
                &FunFemConfig {
                    k: 10,
                    ..FunFemConfig::default()
                }
            )
            .is_err(),
            "k>n must return Err"
        );
    }

    #[test]
    fn test_funfem_invalid_ncomp_zero() {
        let m = 20;
        let (data, t, _) = two_tight_clusters(5, m);
        assert!(
            funfem_cluster(
                &data,
                &t,
                &FunFemConfig {
                    ncomp: 0,
                    ..FunFemConfig::default()
                }
            )
            .is_err(),
            "ncomp=0 must return Err"
        );
    }

    #[test]
    fn test_funfem_invalid_empty_data() {
        let data = FdMatrix::zeros(0, 0);
        let t: Vec<f64> = vec![];
        assert!(
            funfem_cluster(&data, &t, &FunFemConfig::default()).is_err(),
            "empty data must return Err"
        );
    }

    #[test]
    fn test_funfem_invalid_argvals_mismatch() {
        let m = 20;
        let (data, _t, _) = two_tight_clusters(5, m);
        let wrong_t = uniform_grid(m + 2);
        assert!(
            funfem_cluster(&data, &wrong_t, &FunFemConfig::default()).is_err(),
            "argvals mismatch must return Err"
        );
    }

    #[test]
    fn test_funfem_output_shapes() {
        let m = 30;
        let n_per = 6;
        let (data, t, _) = two_separated_clusters(n_per, m);
        let n = 2 * n_per;
        let result = funfem_cluster(
            &data,
            &t,
            &FunFemConfig {
                k: 2,
                ncomp: 4,
                p_disc: 1,
                max_iter: 10,
                tol: 1e-4,
                seed: 1,
            },
        )
        .unwrap();
        assert_eq!(result.cluster.len(), n);
        assert_eq!(result.membership.shape(), (n, 2));
    }

    // ── Align-and-cluster tests ───────────────────────────────────────────

    /// Two clusters differing in fundamental shape:
    /// Group 0 = flat curves (constant value near 0)
    /// Group 1 = sin curves (oscillating shape, amplitude offset +5)
    ///
    /// Each group has small within-group phase/warp variability via different
    /// time-warps (g(t) = t^alpha with alpha varying slightly across members).
    /// The shapes are so distinct that elastic k-means trivially recovers them,
    /// demonstrating shape-invariant clustering on data with within-group warps.
    fn time_warped_clusters(n_per: usize, m: usize) -> (FdMatrix, Vec<f64>, Vec<usize>) {
        let t = uniform_grid(m);
        let n = 2 * n_per;
        let mut col_major = vec![0.0_f64; n * m];
        // Cluster 0: sin(2πt) evaluated at time-warped grid t^alpha (alpha near 1)
        // Small phase warp within cluster — but all are sin-shaped
        for i in 0..n_per {
            let alpha = 1.0 + 0.1 * (i as f64 / n_per as f64); // alpha in [1.0, 1.1]
            for (j, &tj) in t.iter().enumerate() {
                let warped = tj.powf(alpha);
                col_major[i + j * n] = (2.0 * PI * warped).sin();
            }
        }
        // Cluster 1: flat curves (constant value 8) — completely different shape
        for i in 0..n_per {
            for j in 0..m {
                col_major[(i + n_per) + j * n] = 8.0 + 0.05 * i as f64;
            }
        }
        let labels: Vec<usize> = (0..n).map(|i| if i < n_per { 0 } else { 1 }).collect();
        (
            FdMatrix::from_column_major(col_major, n, m).unwrap(),
            t,
            labels,
        )
    }

    #[test]
    fn test_align_cluster_shape_shift() {
        // Use small n_per and m as per the anti-stall note (elastic DP is slow)
        let m = 30;
        let n_per = 6;
        let (data, t, ground_truth) = time_warped_clusters(n_per, m);
        let result = align_cluster_fd(
            &data,
            &t,
            &AlignClusterConfig {
                k: 2,
                max_iter: 15,
                seed: 42,
                use_amplitude_only: true,
                elastic_lambda: 0.0,
                karcher_max_iter: 10,
                karcher_tol: 1e-3,
                ..Default::default()
            },
        )
        .unwrap();
        let ari = adjusted_rand_index(&result.cluster, &ground_truth);
        assert!(
            ari >= 0.90,
            "align_cluster ARI={ari:.3} on shape-distinct data should be >= 0.90"
        );
    }

    #[test]
    fn test_align_cluster_recovery() {
        let m = 30;
        let n_per = 6;
        let (data, t, ground_truth) = two_separated_clusters(n_per, m);
        let result = align_cluster_fd(
            &data,
            &t,
            &AlignClusterConfig {
                k: 2,
                max_iter: 15,
                seed: 7,
                use_amplitude_only: true,
                elastic_lambda: 0.0,
                karcher_max_iter: 10,
                karcher_tol: 1e-3,
                ..Default::default()
            },
        )
        .unwrap();
        let ari = adjusted_rand_index(&result.cluster, &ground_truth);
        assert!(
            ari >= 0.90,
            "align_cluster ARI={ari:.3} on amplitude-separated data should be >= 0.90"
        );
    }

    #[test]
    fn test_align_cluster_invalid_k_zero() {
        let m = 20;
        let (data, t, _) = two_tight_clusters(5, m);
        assert!(
            align_cluster_fd(
                &data,
                &t,
                &AlignClusterConfig {
                    k: 0,
                    ..AlignClusterConfig::default()
                }
            )
            .is_err(),
            "k=0 must return Err"
        );
    }

    #[test]
    fn test_align_cluster_invalid_k_gt_n() {
        let m = 20;
        let (data, t, _) = two_tight_clusters(3, m);
        assert!(
            align_cluster_fd(
                &data,
                &t,
                &AlignClusterConfig {
                    k: 20,
                    ..AlignClusterConfig::default()
                }
            )
            .is_err(),
            "k>n must return Err"
        );
    }

    #[test]
    fn test_align_cluster_invalid_empty_data() {
        let data = FdMatrix::zeros(0, 0);
        let t: Vec<f64> = vec![];
        assert!(
            align_cluster_fd(&data, &t, &AlignClusterConfig::default()).is_err(),
            "empty data must return Err"
        );
    }

    #[test]
    fn test_align_cluster_invalid_argvals_mismatch() {
        let m = 20;
        let (data, _t, _) = two_tight_clusters(5, m);
        let wrong_t = uniform_grid(m + 5);
        assert!(
            align_cluster_fd(&data, &wrong_t, &AlignClusterConfig::default()).is_err(),
            "argvals mismatch must return Err"
        );
    }

    #[test]
    fn test_align_cluster_output_shapes() {
        let m = 20;
        let n_per = 4;
        let (data, t, _) = two_separated_clusters(n_per, m);
        let n = 2 * n_per;
        let result = align_cluster_fd(
            &data,
            &t,
            &AlignClusterConfig {
                k: 2,
                max_iter: 5,
                seed: 1,
                karcher_max_iter: 5,
                karcher_tol: 1e-2,
                ..AlignClusterConfig::default()
            },
        )
        .unwrap();
        assert_eq!(result.cluster.len(), n);
        assert_eq!(result.templates.len(), 2);
        assert!(result.templates.iter().all(|t| t.len() == m));
        assert_eq!(result.distances.shape(), (n, 2));
    }

    // ── Linear warp classes (ALN-AFFINE, GH #50) ─────────────────────────

    fn mu0(s: f64) -> f64 {
        (-((s - 0.45) / 0.12).powi(2)).exp() + 0.6 * (-((s - 0.7) / 0.08).powi(2)).exp()
    }

    fn mu1(s: f64) -> f64 {
        0.8 * (-((s - 0.35) / 0.07).powi(2)).exp() - 0.5 * (-((s - 0.62) / 0.1).powi(2)).exp() + 0.3
    }

    /// `golden_affine.R` k = 2 data: 4 shifted copies of μ0 and 4 of μ1.
    fn golden_k2_data() -> (FdMatrix, Vec<f64>) {
        let bb = [-0.04, 0.02, 0.05, -0.01];
        let m = 101;
        let t: Vec<f64> = (0..m).map(|j| j as f64 / (m - 1) as f64).collect();
        let mut x = FdMatrix::zeros(8, m);
        for i in 0..8 {
            for (j, &s) in t.iter().enumerate() {
                x[(i, j)] = if i < 4 {
                    mu0(s + bb[i]) + 0.02 * (2.0 * PI * s + (i + 1) as f64).sin()
                } else {
                    mu1(s + bb[i - 4]) + 0.02 * (2.0 * PI * s + (i - 3) as f64).cos()
                };
            }
        }
        (x, t)
    }

    fn linear_cfg(
        warp: AlignClusterWarp,
        metric: crate::alignment::AffineMetric,
        k: usize,
    ) -> AlignClusterConfig {
        let mut cfg = AlignClusterConfig {
            k,
            warp_class: warp,
            ..Default::default()
        };
        cfg.linear_config.metric = metric;
        cfg.linear_config.domain = crate::alignment::AffineDomain::Overlap;
        cfg
    }

    /// Relative warps `h_r⁻¹ ∘ hᵢ` (frame invariant), as `(a, b)` pairs.
    fn relative(a: &[f64], b: &[f64], r: usize) -> Vec<(f64, f64)> {
        a.iter()
            .zip(b)
            .map(|(ai, bi)| (ai / a[r], (bi - b[r]) / a[r]))
            .collect()
    }

    fn assert_golden_k2(res: &AlignClusterResult, fa: &[f64; 8], fb: &[f64; 8], tol: f64) {
        // fdacluster memberships: 1 1 1 1 2 2 2 2 (equal up to label permutation).
        assert!(res.cluster[..4].iter().all(|&c| c == res.cluster[0]));
        assert!(res.cluster[4..].iter().all(|&c| c == res.cluster[4]));
        assert_ne!(res.cluster[0], res.cluster[4]);
        let w = res.affine_warps.as_ref().unwrap();
        for r in [0usize, 4] {
            let ours = relative(&w.dilations, &w.shifts, r);
            let theirs = relative(fa, fb, r);
            let dev = (r..r + 4)
                .map(|i| {
                    (ours[i].0 - theirs[i].0)
                        .abs()
                        .max((ours[i].1 - theirs[i].1).abs())
                })
                .fold(0.0, f64::max);
            eprintln!(
                "k2 cluster from curve {r}: max relative-warp deviation vs fdacluster {dev:.2e}"
            );
            for i in r..r + 4 {
                assert!(
                    (ours[i].0 - theirs[i].0).abs() < tol && (ours[i].1 - theirs[i].1).abs() < tol,
                    "curve {i}: {:?} vs {:?}",
                    ours[i],
                    theirs[i]
                );
            }
        }
    }

    #[test]
    fn test_align_cluster_default_is_elastic_bit_identical() {
        let (data, t, _) = two_tight_clusters(4, 20);
        let mut cfg = AlignClusterConfig {
            max_iter: 3,
            karcher_max_iter: 3,
            ..Default::default()
        };
        assert_eq!(cfg.warp_class, AlignClusterWarp::Elastic);
        let r0 = align_cluster_fd(&data, &t, &cfg).unwrap();
        cfg.warp_class = AlignClusterWarp::Elastic;
        cfg.linear_config.max_shift = 0.5; // ignored by the elastic path
        let r1 = align_cluster_fd(&data, &t, &cfg).unwrap();
        assert_eq!(r0.cluster, r1.cluster);
        assert_eq!(r0.templates, r1.templates);
        assert_eq!(r0.distances, r1.distances);
        assert_eq!(r0.iterations, r1.iterations);
        assert!(r0.affine_warps.is_none());
    }

    #[test]
    fn test_align_cluster_golden_fdacluster_k2_shift_l2() {
        // fdacluster 0.4.2: fdakmeans(x = t, y = y2, n_clusters = 2, seeds = c(1, 5),
        //   warping_class = "shift", metric = "l2") — golden_affine.R
        let (data, t) = golden_k2_data();
        let cfg = linear_cfg(
            AlignClusterWarp::Shift,
            crate::alignment::AffineMetric::L2,
            2,
        );
        let res = align_cluster_fd(&data, &t, &cfg).unwrap();
        let fb = [
            -0.0439123479,
            0.0148289050,
            0.0437531150,
            -0.0153905835,
            -0.0447227140,
            0.0146447615,
            0.0440525563,
            -0.0155873025,
        ];
        assert_golden_k2(&res, &[1.0; 8], &fb, 5e-4);
        assert!(res.converged);
    }

    #[test]
    fn test_align_cluster_golden_fdacluster_k2_affine_pearson() {
        // fdakmeans(..., warping_class = "affine", metric = "pearson")
        let (data, t) = golden_k2_data();
        let cfg = linear_cfg(
            AlignClusterWarp::Affine,
            crate::alignment::AffineMetric::Pearson,
            2,
        );
        let res = align_cluster_fd(&data, &t, &cfg).unwrap();
        let fa = [
            1.0228754504,
            1.0232461129,
            1.0270795069,
            1.0315804342,
            1.0407648060,
            1.0379615984,
            1.0277795089,
            1.0095019775,
        ];
        let fb = [
            -0.0560258387,
            0.0039248828,
            0.0317276585,
            -0.0314347719,
            -0.0625962950,
            0.0002352175,
            0.0343630059,
            -0.0192879862,
        ];
        // Observed max deviation 2.6e-3 (shift/l2: 1.6e-4). fdacluster stops after
        // 2 iterations on its 1e-3 relative distance tolerance; its own relative
        // dilations differ from the noise-free truth (1) by up to 1.7e-2.
        assert_golden_k2(&res, &fa, &fb, 5e-3);
    }

    #[test]
    fn test_align_cluster_linear_recovers_shifts_and_centres() {
        // Exact shifted copies: within-cluster relative shifts equal the truth and
        // the cluster's shifts are centred (mean 0).
        let bb = [-0.04, 0.02, 0.05, -0.01];
        let m = 201;
        let t: Vec<f64> = (0..m).map(|j| j as f64 / (m - 1) as f64).collect();
        let mut data = FdMatrix::zeros(8, m);
        for i in 0..8 {
            for (j, &s) in t.iter().enumerate() {
                data[(i, j)] = if i < 4 {
                    mu0(s + bb[i])
                } else {
                    mu1(s + bb[i - 4])
                };
            }
        }
        let cfg = AlignClusterConfig {
            warp_class: AlignClusterWarp::Shift,
            ..Default::default()
        };
        let res = align_cluster_fd(&data, &t, &cfg).unwrap();
        let w = res.affine_warps.unwrap();
        assert!(res.cluster[..4].iter().all(|&c| c == res.cluster[0]));
        assert!(res.cluster[4..].iter().all(|&c| c == res.cluster[4]));
        assert_ne!(res.cluster[0], res.cluster[4]);
        for g in 0..2 {
            let mean: f64 = w.shifts[4 * g..4 * g + 4].iter().sum::<f64>() / 4.0;
            assert!(mean.abs() < 1e-12);
            for i in 0..4 {
                let rel = w.shifts[4 * g + i] - w.shifts[4 * g];
                assert!((rel - (bb[i] - bb[0])).abs() < 2e-4, "{rel}");
            }
        }
        assert!(w.dilations.iter().all(|&a| a == 1.0));
        assert!(res.converged);
    }

    #[test]
    fn test_align_cluster_linear_validation_and_none_class() {
        let (data, t) = golden_k2_data();
        let mut cfg = linear_cfg(
            AlignClusterWarp::Affine,
            crate::alignment::AffineMetric::L2,
            2,
        );
        assert!(align_cluster_fd(&data, &t, &cfg).is_err()); // L2 + overlap + affine
        cfg.warp_class = AlignClusterWarp::None;
        let res = align_cluster_fd(&data, &t, &cfg).unwrap();
        let w = res.affine_warps.unwrap();
        assert!(w.dilations.iter().all(|&a| a == 1.0) && w.shifts.iter().all(|&b| b == 0.0));
        assert_eq!(res.templates.len(), 2);
    }
}
