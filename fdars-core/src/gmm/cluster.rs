//! Clustering wrapper and prediction for GMM.

use super::em::{e_step, gmm_em, hard_assignments, resp_to_membership};
use super::init::{build_features, coefficient_features};
use super::{CovType, GmmClusterResult, GmmFitResult};
use crate::basis::projection::{
    fdata_to_basis, fdata_to_basis_with_range, grid_span, BasisProjectionResult,
    ProjectionBasisType,
};
use crate::error::FdarError;
use crate::fit_grid::tolerance;
use crate::grid::validate_argvals;
use crate::helpers::{fdata_interpolate, InterpolationMethod};
use crate::matrix::FdMatrix;
use crate::new_data::check_covariate_rows;

/// Run multiple initializations for a single K and return the best by log-likelihood.
pub(super) fn run_multiple_inits(
    features: &[Vec<f64>],
    k: usize,
    cov_type: CovType,
    max_iter: usize,
    tol: f64,
    n_init: usize,
    base_seed: u64,
) -> Option<GmmFitResult> {
    let mut best: Option<GmmFitResult> = None;
    for init in 0..n_init.max(1) {
        let seed = base_seed.wrapping_add(init as u64 * 1000 + k as u64);
        if let Ok(result) = gmm_em(features, k, cov_type, max_iter, tol, seed) {
            let is_better = best
                .as_ref()
                .map_or(true, |b| result.log_likelihood > b.log_likelihood);
            if is_better {
                best = Some(result);
            }
        }
    }
    best
}

/// Configuration for GMM-based functional clustering.
///
/// Collects all tuning parameters for [`gmm_cluster_with_config`], with sensible
/// defaults obtained via [`GmmClusterConfig::default()`].
///
/// # Example
/// ```no_run
/// use fdars_core::gmm::cluster::GmmClusterConfig;
/// use fdars_core::gmm::CovType;
///
/// let mut config = GmmClusterConfig::default();
/// config.nbasis = 10;
/// config.cov_type = CovType::Full;
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct GmmClusterConfig {
    /// Number of basis functions for projection (default: 5).
    pub nbasis: usize,
    /// Basis type for projection (default: `Bspline`).
    pub basis_type: ProjectionBasisType,
    /// Covariance structure (default: `Diagonal`).
    pub cov_type: CovType,
    /// Scaling factor for covariates (default: 1.0).
    pub cov_weight: f64,
    /// Maximum EM iterations per K (default: 200).
    pub max_iter: usize,
    /// Convergence tolerance (default: 1e-6).
    pub tol: f64,
    /// Number of random initializations per K (default: 3).
    pub n_init: usize,
    /// Base random seed (default: 42).
    pub seed: u64,
    /// If true, select K by ICL; otherwise by BIC (default: false).
    pub use_icl: bool,
}

impl Default for GmmClusterConfig {
    fn default() -> Self {
        Self {
            nbasis: 5,
            basis_type: ProjectionBasisType::Bspline,
            cov_type: CovType::Diagonal,
            cov_weight: 1.0,
            max_iter: 200,
            tol: 1e-6,
            n_init: 3,
            seed: 42,
            use_icl: false,
        }
    }
}

/// GMM clustering using a [`GmmClusterConfig`] struct.
///
/// This is the config-based alternative to [`gmm_cluster`]. It takes data
/// parameters directly and reads all tuning parameters from the config.
///
/// # Arguments
/// * `data` — Functional data matrix (n x m)
/// * `argvals` — Evaluation points (length m)
/// * `covariates` — Optional scalar covariates (n x p)
/// * `k_range` — Range of K values to try
/// * `config` — Tuning parameters
///
/// # Errors
///
/// Returns [`FdarError::ComputationFailed`] if basis projection fails or no
/// valid GMM fit is found for any K in the given range.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn gmm_cluster_with_config(
    data: &FdMatrix,
    argvals: &[f64],
    covariates: Option<&FdMatrix>,
    k_range: &[usize],
    config: &GmmClusterConfig,
) -> Result<GmmClusterResult, FdarError> {
    gmm_cluster(
        data,
        argvals,
        covariates,
        k_range,
        config.nbasis,
        config.basis_type,
        config.cov_type,
        config.cov_weight,
        config.max_iter,
        config.tol,
        config.n_init,
        config.seed,
        config.use_icl,
    )
}

/// Main clustering function: project curves onto basis, concatenate covariates,
/// and fit GMM with automatic K selection.
///
/// # Arguments
/// * `data` — Functional data matrix (n × m)
/// * `argvals` — Evaluation points (length m)
/// * `covariates` — Optional scalar covariates (n × p)
/// * `k_range` — Range of K values to try (e.g., `2..=5`)
/// * `nbasis` — Number of basis functions for projection
/// * `basis_type` — Basis type for projection
/// * `cov_type` — Covariance structure
/// * `cov_weight` — Scaling factor for covariates (default 1.0)
/// * `max_iter` — Maximum EM iterations per K
/// * `tol` — Convergence tolerance
/// * `n_init` — Number of random initializations per K
/// * `seed` — Base random seed
/// * `use_icl` — If true, select K by ICL; otherwise by BIC
///
/// # Errors
///
/// Returns [`FdarError::ComputationFailed`] if basis projection fails or no
/// valid GMM fit is found for any K in the given range.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn gmm_cluster(
    data: &FdMatrix,
    argvals: &[f64],
    covariates: Option<&FdMatrix>,
    k_range: &[usize],
    nbasis: usize,
    basis_type: ProjectionBasisType,
    cov_type: CovType,
    cov_weight: f64,
    max_iter: usize,
    tol: f64,
    n_init: usize,
    seed: u64,
    use_icl: bool,
) -> Result<GmmClusterResult, FdarError> {
    let (features, _d) = build_features(data, argvals, covariates, nbasis, basis_type, cov_weight)
        .ok_or_else(|| FdarError::ComputationFailed {
            operation: "build_features",
            detail: "basis projection failed; check that nbasis <= number of evaluation points and data is non-degenerate".to_string(),
        })?;

    let mut bic_values = Vec::new();
    let mut icl_values = Vec::new();
    let mut best_result: Option<GmmFitResult> = None;
    let mut best_criterion = f64::INFINITY;

    for &k in k_range {
        let best_for_k = run_multiple_inits(&features, k, cov_type, max_iter, tol, n_init, seed);
        let Some(result) = best_for_k else {
            continue;
        };

        bic_values.push((k, result.bic));
        icl_values.push((k, result.icl));

        let criterion = if use_icl { result.icl } else { result.bic };
        if criterion < best_criterion {
            best_criterion = criterion;
            best_result = Some(result);
        }
    }

    best_result
        .map(|mut best| {
            best.argvals_range = Some(grid_span(argvals));
            GmmClusterResult {
                best,
                bic_values,
                icl_values,
            }
        })
        .ok_or_else(|| FdarError::ComputationFailed {
            operation: "gmm_cluster",
            detail: "no valid GMM fit found for any K in range; try widening k_range, increasing n_init, or reducing nbasis".to_string(),
        })
}

/// Basis coefficients of new curves, with the basis on the `range` of the training grid.
///
/// Curves on a longer grid are cut at the ends of `range`, where linear interpolation gives the values.
/// Without `range` the basis is placed on the range of `argvals`.
fn project_new_curves(
    new_data: &FdMatrix,
    argvals: &[f64],
    nbasis: usize,
    basis_type: ProjectionBasisType,
    range: Option<(f64, f64)>,
) -> Result<BasisProjectionResult, FdarError> {
    let span = grid_span(argvals);
    let Some((a, b)) = range.filter(|&r| r != span && argvals.len() == new_data.ncols()) else {
        return fdata_to_basis(new_data, argvals, nbasis, basis_type).ok_or_else(projection_failed);
    };
    let tol = tolerance(&[a, b]);
    if span.0 > a + tol || span.1 < b - tol {
        return Err(FdarError::InvalidParameter {
            parameter: "argvals",
            message: format!(
                "must cover the range of the training grid from {a} to {b}, got {} to {}; there is no \
                 extrapolation",
                span.0, span.1
            ),
        });
    }
    if span.0 >= a - tol && span.1 <= b + tol {
        // The same range up to rounding.
        let points: Vec<f64> = argvals.iter().map(|t| t.clamp(a, b)).collect();
        return fdata_to_basis_with_range(new_data, &points, nbasis, basis_type, Some((a, b)))
            .ok_or_else(projection_failed);
    }
    validate_argvals(argvals, new_data.ncols())?;
    let inside = argvals
        .iter()
        .copied()
        .filter(|&t| t > a + tol && t < b - tol);
    let points: Vec<f64> = std::iter::once(a).chain(inside).chain([b]).collect();
    let cut = fdata_interpolate(new_data, argvals, &points, InterpolationMethod::Linear);
    fdata_to_basis_with_range(&cut, &points, nbasis, basis_type, Some((a, b)))
        .ok_or_else(projection_failed)
}

fn projection_failed() -> FdarError {
    FdarError::ComputationFailed {
        operation: "build_features",
        detail: "basis projection failed for new data; check that new_data has rows, argvals has one finite \
                 point per column and nbasis >= 2"
            .to_string(),
    }
}

/// Predict cluster assignments for new observations.
///
/// # Arguments
/// * `new_data` — New functional data (n_new × m)
/// * `argvals` — Evaluation points
/// * `new_covariates` — Optional scalar covariates for new data
/// * `result` — Fitted GMM result
/// * `nbasis` — Number of basis functions (must match training)
/// * `basis_type` — Basis type (must match training)
/// * `cov_weight` — Covariate weight (must match training)
/// * `cov_type` — Covariance type (must match training)
///
/// The curves are projected onto the basis, so `new_data` may be on another grid than the training
/// curves. The basis covers the range of the training grid
/// ([`argvals_range`](GmmFitResult::argvals_range)):
///
/// - A grid with the same range, up to rounding, is used as it is.
/// - A longer grid is cut to the training range; linear interpolation gives the values at its ends.
/// - A grid that does not cover the training range is an error. There is no extrapolation.
///
/// The part of the grid within the training range should have at least as many points as there are basis
/// functions. A fit of [`gmm_em`] does not know the training range. The basis then covers the range of
/// `argvals`, and curves on another range than the training curves give wrong clusters without a sign.
///
/// # Errors
///
/// Returns [`FdarError::ComputationFailed`] if basis projection fails for the
/// new data.
/// Returns [`FdarError::InvalidDimension`] if `new_covariates` is missing, extra or of the
/// wrong shape, or `nbasis` differs from the fit.
/// Returns [`FdarError::InvalidParameter`] if `argvals` does not cover the range of the training grid, or
/// is longer and not strictly increasing.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn predict_gmm(
    new_data: &FdMatrix,
    argvals: &[f64],
    new_covariates: Option<&FdMatrix>,
    result: &GmmFitResult,
    nbasis: usize,
    basis_type: ProjectionBasisType,
    cov_weight: f64,
    cov_type: CovType,
) -> Result<(Vec<usize>, FdMatrix), FdarError> {
    check_covariate_rows(new_covariates, new_data.nrows(), "new_covariates")?;
    let range = result.argvals_range;
    let projection = project_new_curves(new_data, argvals, nbasis, basis_type, range)?;
    let (features, n_features) =
        coefficient_features(&projection.coefficients, new_covariates, cov_weight);

    let k = result.k;
    let d = result.d;
    if n_features != d {
        return Err(FdarError::InvalidDimension {
            parameter: "new_covariates/nbasis",
            expected: format!("{d} features (basis coefficients + covariates) as in the fit"),
            actual: format!(
                "{n_features} ({} covariates)",
                new_covariates.map_or(0, FdMatrix::ncols)
            ),
        });
    }
    let n = features.len();

    let (resp, _ll) = e_step(
        &features,
        &result.means,
        &result.covariances,
        &result.weights,
        k,
        d,
        cov_type,
    );

    let cluster = hard_assignments(&resp, n, k);
    let membership = resp_to_membership(&resp, n, k);

    Ok((cluster, membership))
}
