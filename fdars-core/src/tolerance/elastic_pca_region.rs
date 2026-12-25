use super::mvtol::{mvnorm_tolerance_factor, MvTolMethod};
use crate::alignment::{
    align_to_target_with_config, check_curve_set, karcher_mean_with_config_and_template,
    srsf_transform, DpEdgeCost, KarcherMeanResult, KarcherTemplate, WarpOptimConfig,
};
use crate::elastic_fpca::{
    build_augmented_srsfs_at, joint_fpca_from_alignment_core, shooting_vectors_from_psis,
    warps_to_normalized_psi, JointFpcaResult,
};
use crate::error::FdarError;
use crate::grid::{middle_index, uneven_cell_widths, weighted_point_sum};
use crate::matrix::FdMatrix;
use crate::warp_grid::WarpGrid;

/// Configuration for [`elastic_pca_tolerance_region`]. Defaults follow fdasrvf
/// 2.6.0 `pcaTB(m = 4, B = 1e5, a = 0.05, p = 0.99)`.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct ElasticPcaToleranceConfig {
    /// Number of joint FPCA components `p` (pcaTB `m`, default 4); clamped to
    /// `n − 1`.
    pub ncomp: usize,
    /// `1 − alpha` is the confidence level (pcaTB `a`, default 0.05).
    pub alpha: f64,
    /// Population proportion covered (pcaTB `p`, default 0.99).
    pub coverage: f64,
    /// Tolerance-factor method (default Krishnamoorthy–Mondal, as pcaTB).
    pub method: MvTolMethod,
    /// Monte Carlo draws for the KM factor (pcaTB `B`, default 100 000).
    pub n_mc: usize,
    /// Phase/amplitude balance `C` of the joint FPCA. `None` (default) picks it
    /// automatically (fdasrsf `find_C`, rank-`ncomp` reconstruction error).
    pub balance_c: Option<f64>,
    /// 0-based grid index of the augmentation coordinate. `None` (default)
    /// uses fdasrvf's `round(m/2)` (1-based) convention.
    pub augmentation_index: Option<usize>,
    /// Karcher-mean iteration cap (default 20, as `time_warping`).
    pub max_iter: usize,
    /// Karcher-mean convergence tolerance (default 1e-4).
    pub tol: f64,
    /// Warp optimiser for the Karcher mean and for aligning new curves.
    /// Default: DP with `nbhd_dim = 10` and
    /// [`DpEdgeCost::PiecewiseLinear`] (fdasrvf 2.6.0's DP).
    pub warp: WarpOptimConfig,
    /// Seed of the KM Monte Carlo (default 42).
    pub seed: u64,
}

impl Default for ElasticPcaToleranceConfig {
    fn default() -> Self {
        let warp = WarpOptimConfig {
            nbhd_dim: 10,
            dp_cost: DpEdgeCost::PiecewiseLinear,
            ..WarpOptimConfig::default()
        };
        Self {
            ncomp: 4,
            alpha: 0.05,
            coverage: 0.99,
            method: MvTolMethod::KrishnamoorthyMondal,
            n_mc: 100_000,
            balance_c: None,
            augmentation_index: None,
            max_iter: 20,
            tol: 1e-4,
            warp,
            seed: 42,
        }
    }
}

/// Tolerance region on joint elastic FPCA scores (fdasrvf `pcaTB`).
///
/// The region is `{x ∈ ℝᵖ : (x − score_mean)ᵀ score_cov⁻¹ (x − score_mean) ≤
/// tolerance_factor}`. Returned by [`elastic_pca_tolerance_region`] and
/// [`elastic_pca_tolerance_region_from_karcher`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct ElasticPcaToleranceRegion {
    /// Tolerance factor `k` (pcaTB `tol`; R `mvtol.region` value).
    pub tolerance_factor: f64,
    /// Method used for `k`.
    pub method: MvTolMethod,
    /// `1 − alpha` confidence level.
    pub alpha: f64,
    /// Population proportion `P`.
    pub coverage: f64,
    /// Joint FPCA of the training curves (scores `n × p`, eigenvalues, `C`,
    /// amplitude / phase eigenvector blocks) — pcaTB `pca`.
    pub joint: JointFpcaResult,
    /// Sample mean of the training scores (length `p`; ≈ 0).
    pub score_mean: Vec<f64>,
    /// Sample covariance of the training scores (`p × p`, divisor `n − 1`;
    /// ≈ `diag(eigenvalues)`).
    pub score_cov: FdMatrix,
    /// Inverse of `score_cov`.
    pub score_cov_inv: FdMatrix,
    /// Squared Mahalanobis distances of the training curves (length `n`).
    pub training_mahalanobis_sq: Vec<f64>,
    /// Karcher mean (length `m`); the alignment template for new curves if there is no
    /// [`karcher_template`](Self::karcher_template).
    pub template: Vec<f64>,
    /// Mean augmented SRSF of the training curves (length `m + 1`).
    pub mean_q: Vec<f64>,
    /// Karcher mean of the training warps on the Hilbert sphere (length `m`).
    pub mean_psi: Vec<f64>,
    /// 0-based augmentation index used.
    pub augmentation_index: usize,
    /// Evaluation grid (length `m`).
    pub argvals: Vec<f64>,
    /// Warp optimiser used to align new curves.
    pub warp: WarpOptimConfig,
    /// What the Karcher mean aligned the training curves to. New curves are aligned with it, so
    /// that a training curve gets its training scores.
    ///
    /// `None` for a region from [`elastic_pca_tolerance_region_from_karcher`] or saved by a version
    /// without this field: new curves are then aligned to [`template`](Self::template).
    #[cfg_attr(feature = "serde", serde(default))]
    pub karcher_template: Option<KarcherTemplate>,
}

/// fdasrvf `jointFPCA`'s augmentation index `id = round(m/2)` (R rounds half
/// to even), converted to 0-based.
fn fdasrvf_aug_index(m: usize) -> usize {
    (m as f64 / 2.0).round_ties_even() as usize - 1
}

fn validate_config(cfg: &ElasticPcaToleranceConfig, n: usize, m: usize) -> Result<(), FdarError> {
    if cfg.ncomp == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "ncomp",
            message: "must be >= 1".to_string(),
        });
    }
    if let Some(id) = cfg.augmentation_index {
        if id >= m {
            return Err(FdarError::InvalidParameter {
                parameter: "augmentation_index",
                message: format!("must be < m = {m}, got {id}"),
            });
        }
    }
    if let Some(c) = cfg.balance_c {
        if !(c > 0.0 && c.is_finite()) {
            return Err(FdarError::InvalidParameter {
                parameter: "balance_c",
                message: format!("must be positive and finite, got {c}"),
            });
        }
    }
    if n < 3 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "at least 3 curves".to_string(),
            actual: n.to_string(),
        });
    }
    cfg.warp.validate()
}

/// fdasrvf `pcaTB`-compatible tolerance region for elastic functional data.
///
/// 1. Karcher mean alignment with `cfg.warp` (fdasrvf `time_warping`).
/// 2. Joint amplitude + phase FPCA with `cfg.ncomp` components (fdasrvf
///    `jointFPCA`, see [Details](#details) below for the `C` and augmentation
///    conventions).
/// 3. Multivariate normal tolerance factor on the `n × p` scores
///    ([`mvnorm_tolerance_factor`], R `tolerance::mvtol.region`).
///
/// The result tests new curves with
/// [`ElasticPcaToleranceRegion::contains_curves`]. See [Details](#details) below for how this differs from
/// [`elastic_tolerance_band`](super::elastic_tolerance_band).
///
/// # Errors
/// [`FdarError::InvalidDimension`] for fewer than 3 curves or a mismatched
/// grid; [`FdarError::InvalidParameter`] for an invalid configuration (see
/// [`mvnorm_tolerance_factor`]); [`FdarError::ComputationFailed`] if the FPCA
/// or the score covariance is degenerate.
///
/// # Examples
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::tolerance::{elastic_pca_tolerance_region, ElasticPcaToleranceConfig};
///
/// let (n, m) = (15, 41);
/// let t: Vec<f64> = (0..m).map(|j| j as f64 / (m - 1) as f64).collect();
/// let mut data = FdMatrix::zeros(n, m);
/// for i in 0..n {
///     let (a, s) = (1.0 + 0.04 * i as f64, 0.01 * (i as f64 - 7.0));
///     for j in 0..m {
///         data[(i, j)] =
///             a * (-(t[j] - 0.5 - s).powi(2) / 0.02).exp() + 0.2 * ((i % 3) as f64) * t[j];
///     }
/// }
/// let mut cfg = ElasticPcaToleranceConfig::default();
/// cfg.ncomp = 3;
/// cfg.n_mc = 2_000;
/// let region = elastic_pca_tolerance_region(&data, &t, &cfg)?;
/// assert!(region.tolerance_factor > 0.0);
/// // Training curves sit inside the region (their Mahalanobis distances are small).
/// let inside = region.training_mahalanobis_sq.iter()
///     .filter(|&&d| d <= region.tolerance_factor).count();
/// assert_eq!(inside, n);
/// # Ok::<(), fdars_core::FdarError>(())
/// ```
///
/// # Details
///
/// fdasrvf `pcaTB`-compatible elastic tolerance region on joint FPCA scores.
///
/// fdasrvf 2.6.0 `pcaTB(f, time, m, B, a, p)` runs `time_warping` →
/// `jointFPCA(no = m)` → `tolerance::mvtol.region(coef, alpha = a, P = p, B)`.
/// [`elastic_pca_tolerance_region`] does the same with fdars' Karcher
/// alignment and joint FPCA, and returns the hyper-ellipsoid
/// `{x : (x − x̄)ᵀ S⁻¹ (x − x̄) ≤ k}` on the joint (amplitude + phase) scores
/// together with the state needed to score and test new curves.
///
/// # How this differs from [`elastic_tolerance_band`](super::elastic_tolerance_band)
///
/// | | `elastic_pca_tolerance_region` (pcaTB) | `elastic_tolerance_band` |
/// |---|---|---|
/// | object | one ellipsoid in the `p`-dimensional joint score space | a band `[lower(t), upper(t)]` over t |
/// | variability | amplitude **and** phase (joint FPCA) | amplitude only (aligned curves) |
/// | calibration | factor `k` of a multivariate normal tolerance region (Krishnamoorthy–Mondal Monte Carlo, a pivotal quantity in `(n, p, α, P)`) | bootstrap of FPCA scores, pointwise or sup-norm critical value |
/// | guarantee | with confidence `1 − α`, the ellipsoid contains ≥ `P` of the score population (under normal scores) | band contains a curve with probability ≈ coverage |
/// | membership | a curve is inside iff its projected scores satisfy the inequality | a curve is inside iff it lies in the band at every t (or pointwise) |
///
/// The region only constrains the `p` retained score directions: a curve that
/// differs from the training curves mostly in discarded directions (or, for
/// very large warps, where the shooting vectors saturate) can still be inside.
///
/// # Comparability with fdasrvf 2.6.0
///
/// * Joint FPCA is fdasrvf's `jointFPCA`: augmented SRSFs (extra coordinate
///   `sign(f(t_id))·√|f(t_id)|` at R's 1-based `id = round(m/2)`, i.e. the
///   0-based index `round_half_even(m/2) − 1`, which differs from fdars'
///   [`joint_fpca`](crate::elastic_fpca::joint_fpca) index `m/2` whenever
///   `m mod 4 ≠ 3`) stacked with `C`·shooting vectors of the warps.
/// * The balance weight `C`: fdasrvf 2.6.0 `jointFPCA` chooses `C` with
///   `optimize(findC, ...)`, but calls `findC` with *all* `m` components, so the
///   reconstruction is exact and the objective is flat up to rounding — the
///   selected `C` is numerically arbitrary. fdars' automatic choice
///   (`balance_c = None`) minimises the rank-`ncomp` reconstruction error
///   (fdasrsf `find_C`). To reproduce a specific R run, pass R's `C`.
/// * Alignment: with [`ElasticPcaToleranceConfig::default`] the DP is fdasrvf
///   2.6.0's (`nbhd_dim = 10`, piecewise-linear edge cost), which reproduces its
///   pairwise warps exactly on identical SRSFs. `time_warping` itself differs
///   (spline-derivative SRSFs since fdasrvf 2.5.1, its own template and
///   centring), so the Karcher stage agrees only approximately.
/// * The KM factor uses fdars' random numbers, so it agrees with R in
///   distribution (Monte Carlo error `∝ 1/√n_mc`), not draw for draw.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn elastic_pca_tolerance_region(
    data: &FdMatrix,
    argvals: &[f64],
    cfg: &ElasticPcaToleranceConfig,
) -> Result<ElasticPcaToleranceRegion, FdarError> {
    let (n, m) = data.shape();
    validate_config(cfg, n, m)?;
    let (karcher, template) =
        karcher_mean_with_config_and_template(data, argvals, cfg.max_iter, cfg.tol, &cfg.warp)?;
    let region = elastic_pca_tolerance_region_from_karcher(&karcher, argvals, cfg)?;
    Ok(ElasticPcaToleranceRegion {
        karcher_template: Some(template),
        ..region
    })
}

/// [`elastic_pca_tolerance_region`] from an existing alignment.
///
/// Uses `karcher.aligned_data`, `karcher.gammas`, `karcher.aligned_srsfs`
/// (recomputed from the aligned curves when `None`) and `karcher.mean` (the
/// template new curves are aligned to). Any alignment can be supplied through
/// [`KarcherMeanResult::new`], e.g. fdasrvf's `time_warping` output; then
/// steps 2–3 reproduce fdasrvf `jointFPCA` + `mvtol.region` (given the same
/// `C`). `cfg.max_iter` and `cfg.tol` are unused.
///
/// # Errors
/// As [`elastic_pca_tolerance_region`]; also
/// [`FdarError::InvalidDimension`] if the fields of `karcher` disagree in
/// shape with each other or with `argvals`.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn elastic_pca_tolerance_region_from_karcher(
    karcher: &KarcherMeanResult,
    argvals: &[f64],
    cfg: &ElasticPcaToleranceConfig,
) -> Result<ElasticPcaToleranceRegion, FdarError> {
    let (n, m) = karcher.aligned_data.shape();
    validate_config(cfg, n, m)?;
    check_karcher_shapes(karcher, argvals)?;

    let aug = cfg
        .augmentation_index
        .unwrap_or_else(|| middle_index(argvals, fdasrvf_aug_index(m)));
    let core = joint_fpca_from_alignment_core(
        &karcher.aligned_data,
        karcher.aligned_srsfs.as_ref(),
        &karcher.gammas,
        argvals,
        cfg.ncomp,
        cfg.balance_c,
        aug,
    )?;
    let p = core.result.eigenvalues.len();
    let tolerance_factor = mvnorm_tolerance_factor(
        n,
        p,
        cfg.alpha,
        cfg.coverage,
        cfg.method,
        cfg.n_mc,
        cfg.seed,
    )?;
    let (score_mean, score_cov) = mean_and_cov(&core.result.scores);
    let score_cov_inv = invert_spd(&score_cov)?;
    let training_mahalanobis_sq = (0..n)
        .map(|i| mahalanobis_sq_with(&core.result.scores.row(i), &score_mean, &score_cov_inv))
        .collect();

    Ok(ElasticPcaToleranceRegion {
        tolerance_factor,
        method: cfg.method,
        alpha: cfg.alpha,
        coverage: cfg.coverage,
        joint: core.result,
        score_mean,
        score_cov,
        score_cov_inv,
        training_mahalanobis_sq,
        template: karcher.mean.clone(),
        mean_q: core.mean_q,
        mean_psi: core.mean_psi,
        augmentation_index: aug,
        argvals: argvals.to_vec(),
        warp: cfg.warp.clone(),
        karcher_template: None,
    })
}

fn check_karcher_shapes(karcher: &KarcherMeanResult, argvals: &[f64]) -> Result<(), FdarError> {
    let (n, m) = karcher.aligned_data.shape();
    let srsf_ok = karcher
        .aligned_srsfs
        .as_ref()
        .map_or(true, |q| q.shape() == (n, m));
    if argvals.len() != m || karcher.gammas.shape() != (n, m) || karcher.mean.len() != m || !srsf_ok
    {
        return Err(FdarError::InvalidDimension {
            parameter: "karcher/argvals",
            expected: format!(
                "aligned_data, gammas (and aligned_srsfs) {n}x{m}, mean and argvals length {m}"
            ),
            actual: format!(
                "gammas {:?}, mean {}, argvals {}",
                karcher.gammas.shape(),
                karcher.mean.len(),
                argvals.len()
            ),
        });
    }
    Ok(())
}

pub(super) fn mean_and_cov(scores: &FdMatrix) -> (Vec<f64>, FdMatrix) {
    let (n, p) = scores.shape();
    let mean: Vec<f64> = (0..p)
        .map(|k| scores.column(k).iter().sum::<f64>() / n as f64)
        .collect();
    let mut cov = FdMatrix::zeros(p, p);
    for a in 0..p {
        for b in a..p {
            let s: f64 = (0..n)
                .map(|i| (scores[(i, a)] - mean[a]) * (scores[(i, b)] - mean[b]))
                .sum::<f64>()
                / (n as f64 - 1.0);
            cov[(a, b)] = s;
            cov[(b, a)] = s;
        }
    }
    (mean, cov)
}

pub(super) fn invert_spd(cov: &FdMatrix) -> Result<FdMatrix, FdarError> {
    let p = cov.nrows();
    let chol =
        nalgebra::Cholesky::new(cov.to_dmatrix()).ok_or_else(|| FdarError::ComputationFailed {
            operation: "score covariance Cholesky",
            detail: "joint FPCA scores have a singular covariance; reduce ncomp".to_string(),
        })?;
    let inv = chol.inverse();
    debug_assert_eq!(inv.nrows(), p);
    Ok(FdMatrix::from_dmatrix(&inv))
}

pub(super) fn mahalanobis_sq_with(x: &[f64], mean: &[f64], inv: &FdMatrix) -> f64 {
    let p = mean.len();
    let d: Vec<f64> = (0..p).map(|k| x[k] - mean[k]).collect();
    let mut s = 0.0;
    for a in 0..p {
        for b in 0..p {
            s += d[a] * inv[(a, b)] * d[b];
        }
    }
    s
}

impl ElasticPcaToleranceRegion {
    /// Number of score dimensions `p`.
    pub fn ncomp(&self) -> usize {
        self.score_mean.len()
    }

    /// Squared Mahalanobis distance `(x − x̄)ᵀ S⁻¹ (x − x̄)` of a score vector.
    ///
    /// # Errors
    /// [`FdarError::InvalidDimension`] if `scores.len() != p`.
    pub fn mahalanobis_sq(&self, scores: &[f64]) -> Result<f64, FdarError> {
        if scores.len() != self.ncomp() {
            return Err(FdarError::InvalidDimension {
                parameter: "scores",
                expected: self.ncomp().to_string(),
                actual: scores.len().to_string(),
            });
        }
        Ok(mahalanobis_sq_with(
            scores,
            &self.score_mean,
            &self.score_cov_inv,
        ))
    }

    /// Whether a score vector lies in the tolerance region.
    ///
    /// # Errors
    /// As [`mahalanobis_sq`](Self::mahalanobis_sq).
    pub fn contains_scores(&self, scores: &[f64]) -> Result<bool, FdarError> {
        Ok(self.mahalanobis_sq(scores)? <= self.tolerance_factor)
    }

    /// Joint FPCA scores of curves that are already aligned to
    /// [`template`](Self::template) with warps `gammas` (both `n × m`):
    /// `scoreₖ = ⟨q̃ − mean_q, vertₖ⟩ + C⟨v, horizₖ⟩` with the augmented SRSF
    /// `q̃` and the shooting vector `v` of the warp at
    /// [`mean_psi`](Self::mean_psi). On the training alignment this
    /// reproduces [`joint.scores`](JointFpcaResult::scores).
    ///
    /// # Errors
    /// [`FdarError::InvalidDimension`] on a shape mismatch.
    pub fn project_aligned(
        &self,
        aligned: &FdMatrix,
        gammas: &FdMatrix,
    ) -> Result<FdMatrix, FdarError> {
        let m = self.argvals.len();
        let (n, ma) = aligned.shape();
        if ma != m || gammas.shape() != (n, m) {
            return Err(FdarError::InvalidDimension {
                parameter: "aligned/gammas",
                expected: format!("both n x {m}"),
                actual: format!("{:?} and {:?}", aligned.shape(), gammas.shape()),
            });
        }
        let time = WarpGrid::new(&self.argvals).time;
        let widths = uneven_cell_widths(&self.argvals);
        let psis = warps_to_normalized_psi(gammas, &self.argvals);
        let shooting = shooting_vectors_from_psis(&psis, &self.mean_psi, &time);
        let qn = srsf_transform(aligned, &self.argvals);
        let q_aug = build_augmented_srsfs_at(&qn, aligned, n, m, self.augmentation_index);
        let p = self.ncomp();
        let c = self.joint.balance_c;
        let mut scores = FdMatrix::zeros(n, p);
        for i in 0..n {
            for k in 0..p {
                let vert =
                    |j: usize| (q_aug[(i, j)] - self.mean_q[j]) * self.joint.vert_component[(k, j)];
                let amp = weighted_point_sum(m, widths.as_deref(), vert) + vert(m);
                let phase = weighted_point_sum(m, widths.as_deref(), |j| {
                    shooting[(i, j)] * self.joint.horiz_component[(k, j)]
                });
                scores[(i, k)] = amp + c * phase;
            }
        }
        Ok(scores)
    }

    /// Joint FPCA scores of new (unaligned) curves: each curve is aligned as the training curves
    /// ([`karcher_template`](Self::karcher_template)), or to [`template`](Self::template), with
    /// [`warp`](Self::warp), then projected with [`project_aligned`](Self::project_aligned).
    ///
    /// `data` must be on the grid of the fit; only the number of points is checked. Move curves on another
    /// grid to it with [`FitGrid::curves_on_fit_grid`](crate::fit_grid::FitGrid::curves_on_fit_grid).
    ///
    /// # Errors
    /// [`FdarError::InvalidDimension`] if `data.ncols() != m`, [`FdarError::InvalidParameter`] if a
    /// value is NaN or infinite.
    pub fn project(&self, data: &FdMatrix) -> Result<FdMatrix, FdarError> {
        if let Some(template) = &self.karcher_template {
            check_curve_set(data, &self.argvals)?;
            template.check(self.argvals.len())?;
            let (gammas, aligned) = template.align(data, &self.argvals, &self.warp);
            return self.project_aligned(&aligned, &gammas);
        }
        let aln = align_to_target_with_config(data, &self.template, &self.argvals, &self.warp)?;
        self.project_aligned(&aln.aligned_data, &aln.gammas)
    }

    /// Membership of new curves (one flag per row of `data`).
    ///
    /// # Errors
    /// As [`project`](Self::project).
    pub fn contains_curves(&self, data: &FdMatrix) -> Result<Vec<bool>, FdarError> {
        let scores = self.project(data)?;
        Ok((0..scores.nrows())
            .map(|i| {
                mahalanobis_sq_with(&scores.row(i), &self.score_mean, &self.score_cov_inv)
                    <= self.tolerance_factor
            })
            .collect())
    }
}
