//! Clustering wrapper and prediction for GMM.

use super::covariance::data_scaled_reg;
use super::em::{
    check_finite_features, e_step, gmm_em, hard_assignments, m_step, resp_to_membership,
};
use super::init::{build_features, coefficient_features};
use super::{CovType, GmmClusterResult, GmmFitResult};
use crate::basis::projection::{
    basis_to_fdata_with_range, fdata_to_basis, fdata_to_basis_with_range, grid_span,
    BasisProjectionResult, ProjectionBasisType,
};
use crate::error::FdarError;
use crate::fit_grid::tolerance;
use crate::grid::{validate_argvals, validate_points};
use crate::helpers::{fdata_interpolate, InterpolationMethod};
use crate::linalg::{check_finite_input, symmetric_eigen_checked};
use crate::matrix::FdMatrix;
use crate::new_data::{check_covariate_rows, NO_LABEL};
use nalgebra::{DMatrix, DVector};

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
/// Returns [`FdarError::InvalidParameter`] if `data`, `covariates` or `cov_weight` are NaN or infinite.
/// Returns [`FdarError::InvalidDimension`] if `covariates` does not have one row per curve.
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
/// Returns [`FdarError::InvalidParameter`] if `data`, `covariates` or `cov_weight` are NaN or infinite.
/// Returns [`FdarError::InvalidDimension`] if `covariates` does not have one row per curve.
///
/// # Examples
///
/// ```
/// use fdars_core::basis::ProjectionBasisType;
/// use fdars_core::gmm::{gmm_cluster, CovType};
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
/// let r = gmm_cluster(
///     &data, &t, None, &[1, 2, 3], 5, ProjectionBasisType::Fourier, CovType::Diagonal, 1.0, 100, 1e-6, 3, 42, false,
/// )
/// .unwrap();
/// // The BIC finds the two groups.
/// assert_eq!(r.best.k, 2);
/// let c = &r.best.cluster;
/// assert!((0..20).all(|i| (c[i] == c[0]) == (i < 10)));
/// ```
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
    check_finite_input(data.as_slice(), "data")?;
    check_covariate_rows(covariates, data.nrows(), "covariates")?;
    if let Some(covariates) = covariates {
        check_finite_input(covariates.as_slice(), "covariates")?;
        check_finite_input(&[cov_weight], "cov_weight")?;
    }
    let (features, _d) = build_features(data, argvals, covariates, nbasis, basis_type, cov_weight)
        .ok_or_else(|| FdarError::ComputationFailed {
            operation: "build_features",
            detail: "basis projection failed; check that nbasis <= number of evaluation points and data is non-degenerate".to_string(),
        })?;
    // Finite input can still overflow.
    check_finite_features(&features)?;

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
            let span = grid_span(argvals);
            best.argvals_range = Some(span);
            best.coefficients_determined =
                undetermined_projector(argvals, nbasis, basis_type, span).is_none();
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

/// Basis coefficients of new curves, with the basis on the `range` of the training grid, and the points
/// they come from.
///
/// Curves on a longer grid are cut at the ends of `range`, where linear interpolation gives the values.
/// Without `range` the basis is placed on the range of `argvals`.
fn project_new_curves(
    new_data: &FdMatrix,
    argvals: &[f64],
    nbasis: usize,
    basis_type: ProjectionBasisType,
    range: Option<(f64, f64)>,
) -> Result<(BasisProjectionResult, Vec<f64>), FdarError> {
    let span = grid_span(argvals);
    let Some((a, b)) = range.filter(|&r| r != span && argvals.len() == new_data.ncols()) else {
        return fdata_to_basis(new_data, argvals, nbasis, basis_type)
            .map(|p| (p, argvals.to_vec()))
            .ok_or_else(projection_failed);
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
            .map(|p| (p, points))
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
        .map(|p| (p, points))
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

/// Projector onto the coefficients that values at `points` determine; the others are 0 in the least-squares
/// solution of smallest norm. `None` if the basis cannot be evaluated there.
fn coefficient_projector(
    points: &[f64],
    nbasis: usize,
    basis_type: ProjectionBasisType,
    range: (f64, f64),
) -> Option<DMatrix<f64>> {
    let project =
        |x: &FdMatrix| fdata_to_basis_with_range(x, points, nbasis, basis_type, Some(range));
    let size = project(&FdMatrix::zeros(1, points.len()))?.n_basis;
    let mut identity = FdMatrix::zeros(size, size);
    for j in 0..size {
        identity[(j, j)] = 1.0;
    }
    // One basis function per row.
    let basis = basis_to_fdata_with_range(&identity, points, nbasis, basis_type, Some(range));
    let p = project(&basis)?;
    let p = p.coefficients.to_dmatrix();
    Some(0.5 * (&p + p.transpose()))
}

/// [`coefficient_projector`] if `points` determine fewer coefficients than a dense grid.
fn undetermined_projector(
    points: &[f64],
    nbasis: usize,
    basis_type: ProjectionBasisType,
    (a, b): (f64, f64),
) -> Option<DMatrix<f64>> {
    let own = coefficient_projector(points, nbasis, basis_type, (a, b))?;
    let last = 5 * own.nrows();
    let dense: Vec<f64> = (0..=last)
        .map(|j| (a + (b - a) * j as f64 / last as f64).clamp(a, b))
        .collect();
    let all = coefficient_projector(&dense, nbasis, basis_type, (a, b))?;
    (own.trace().round() < all.trace().round()).then_some(own)
}

/// Orthonormal directions of the features that the grid of the new curves determines (one per column), or
/// `None` if the coefficients can be compared with those of the fit as they are.
fn determined_directions(
    projection: &BasisProjectionResult,
    points: &[f64],
    nbasis: usize,
    basis_type: ProjectionBasisType,
    result: &GmmFitResult,
) -> Option<DMatrix<f64>> {
    let range = result
        .argvals_range
        .filter(|_| result.coefficients_determined)?;
    let own = undetermined_projector(points, nbasis, basis_type, range)?;
    let eigen = symmetric_eigen_checked(own, "directions of the coefficients").ok()?;
    let size = projection.n_basis;
    let kept: Vec<usize> = (0..size).filter(|&j| eigen.eigenvalues[j] > 0.5).collect();
    let n_covariates = result.d - size;
    Some(DMatrix::from_fn(
        result.d,
        kept.len() + n_covariates,
        |i, j| match kept.get(j) {
            Some(&column) if i < size => eigen.eigenvectors[(i, column)],
            Some(_) => 0.0,
            None => f64::from(u8::from(i >= size && i - size == j - kept.len())),
        },
    ))
}

/// Features, component means and full covariances in the directions `u`.
fn reduce_mixture(
    features: &[Vec<f64>],
    result: &GmmFitResult,
    cov_type: CovType,
    u: &DMatrix<f64>,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let reduce = |rows: &[Vec<f64>]| -> Vec<Vec<f64>> {
        rows.iter()
            .map(|row| u.tr_mul(&DVector::from_column_slice(row)).data.into())
            .collect()
    };
    let covariances = result
        .covariances
        .iter()
        .map(|cov| {
            let full = match cov_type {
                CovType::Full => DMatrix::from_row_slice(result.d, result.d, cov),
                CovType::Diagonal => DMatrix::from_diagonal(&DVector::from_column_slice(cov)),
            };
            (u.transpose() * full * u).data.into()
        })
        .collect();
    (reduce(features), reduce(&result.means), covariances)
}

/// The mixture of a [`gmm_cluster`] fit for curves that are observed on another grid.
///
/// The basis coefficients of a curve depend on its grid if the basis cannot represent the curve exactly: a
/// Fourier basis with a curve that does not end where it starts, or few functions with a narrow peak.
/// [`predict_gmm`] compares the coefficients of new curves with the means and covariances on the training grid. With
/// curves on a coarser grid this can move many of them to another cluster. This function takes the values of the
/// training curves at the points of the new grid, by linear interpolation, and computes the means and
/// covariances from their coefficients there. The memberships and weights of the training curves stay.
///
/// Pass the result to [`predict_gmm`] together with new curves on `new_argvals`. It does not suit any other
/// grid. If `new_argvals` are the points of `argvals`, the result is `fit`.
///
/// # Limits
///
/// Too few points cannot show every difference between the clusters. If they do not determine all basis
/// coefficients, [`coefficients_determined`](GmmFitResult::coefficients_determined) of the result is `false`.
/// In simulations 27 % of the curves still got another cluster with 3 points, and 19 % with 4.
///
/// # Arguments
/// * `fit` — Fitted GMM result
/// * `data`, `argvals`, `covariates` — The training data of `fit`
/// * `new_argvals` — Evaluation points of the new curves, which must cover the training range
/// * `nbasis`, `basis_type`, `cov_weight`, `cov_type` — As in the fit
///
/// `log_likelihood`, `bic` and `icl` remain those of the fit.
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if the training data do not have the shape of the fit.
/// Returns [`FdarError::InvalidParameter`] if `data`, `covariates` or `cov_weight` are not finite, `fit` has no
/// [`argvals_range`](GmmFitResult::argvals_range) or another one than `argvals`, or `new_argvals` does not cover it or
/// is not strictly increasing.
/// Returns [`FdarError::ComputationFailed`] if the basis projection fails.
///
/// # Examples
///
/// ```
/// use fdars_core::basis::ProjectionBasisType::Fourier;
/// use fdars_core::gmm::{gmm_cluster, gmm_on_grid, predict_gmm, CovType::Full};
/// use fdars_core::matrix::FdMatrix;
///
/// // Two groups of straight lines, which a Fourier basis cannot represent.
/// let curves = |t: &[f64]| {
///     let value = |i: usize, t: f64| {
///         let i = i as f64;
///         (i % 2.0) * (1.0 + t) + 0.1 * (i.sin() + (2.3 * i).cos() * t)
///     };
///     let values = t.iter().flat_map(|&t| (0..60).map(move |i| value(i, t)));
///     FdMatrix::from_column_major(values.collect(), 60, t.len()).unwrap()
/// };
/// let fine: Vec<f64> = (0..41).map(|j| f64::from(j) / 40.0).collect();
/// let coarse: Vec<f64> = (0..7).map(|j| f64::from(j) / 6.0).collect();
/// let x = curves(&fine);
/// let fit = gmm_cluster(&x, &fine, None, &[2], 5, Fourier, Full, 1.0, 200, 1e-6, 3, 42, false)?.best;
/// let on_coarse = gmm_on_grid(&fit, &x, &fine, None, &coarse, 5, Fourier, 1.0, Full)?;
/// let (labels, _) = predict_gmm(&curves(&coarse), &coarse, None, &on_coarse, 5, Fourier, 1.0, Full)?;
/// assert_eq!(labels, fit.cluster);
/// # Ok::<(), fdars_core::FdarError>(())
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn gmm_on_grid(
    fit: &GmmFitResult,
    data: &FdMatrix,
    argvals: &[f64],
    covariates: Option<&FdMatrix>,
    new_argvals: &[f64],
    nbasis: usize,
    basis_type: ProjectionBasisType,
    cov_weight: f64,
    cov_type: CovType,
) -> Result<GmmFitResult, FdarError> {
    let n = data.nrows();
    if n != fit.membership.nrows() {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: format!("{} rows (the curves of the fit)", fit.membership.nrows()),
            actual: format!("{n} rows"),
        });
    }
    check_covariate_rows(covariates, n, "covariates")?;
    check_finite_input(data.as_slice(), "data")?;
    if let Some(covariates) = covariates {
        check_finite_input(covariates.as_slice(), "covariates")?;
        check_finite_input(&[cov_weight], "cov_weight")?;
    }
    validate_argvals(argvals, data.ncols())?;
    validate_points(new_argvals, new_argvals.len(), "new_argvals")?;
    let range = fit.argvals_range.filter(|&r| r == grid_span(argvals));
    let Some(range) = range.filter(|_| !new_argvals.is_empty()) else {
        return Err(FdarError::InvalidParameter {
            parameter: "argvals",
            message: format!(
                "must be the training grid of a fit of gmm_cluster, whose range is {:?}",
                fit.argvals_range
            ),
        });
    };

    // The points that predict_gmm uses for this grid.
    let shape = FdMatrix::zeros(1, new_argvals.len());
    let (_, points) = project_new_curves(&shape, new_argvals, nbasis, basis_type, Some(range))?;
    if points == argvals {
        return Ok(fit.clone());
    }
    let values = fdata_interpolate(data, argvals, &points, InterpolationMethod::Linear);
    let projection = fdata_to_basis_with_range(&values, &points, nbasis, basis_type, Some(range))
        .ok_or_else(projection_failed)?;
    let (features, d) = coefficient_features(&projection.coefficients, covariates, cov_weight);
    if d != fit.d {
        return Err(wrong_features(fit.d, d, covariates));
    }
    check_finite_features(&features)?;

    let k = fit.k;
    let resp: Vec<f64> = (0..n * k).map(|i| fit.membership[(i / k, i % k)]).collect();
    let reg = data_scaled_reg(&features, d);
    let (means, covariances, _) = m_step(&features, &resp, k, d, cov_type, reg);
    Ok(GmmFitResult {
        means,
        covariances,
        coefficients_determined: undetermined_projector(&points, nbasis, basis_type, range)
            .is_none(),
        ..fit.clone()
    })
}

fn wrong_features(expected: usize, actual: usize, covariates: Option<&FdMatrix>) -> FdarError {
    FdarError::InvalidDimension {
        parameter: "new_covariates/nbasis",
        expected: format!("{expected} features (basis coefficients + covariates) as in the fit"),
        actual: format!(
            "{actual} ({} covariates)",
            covariates.map_or(0, FdMatrix::ncols)
        ),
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
/// A grid with too few points within the training range, usually fewer than there are basis functions, does not
/// determine all coefficients. The memberships are then those given the values at these points; they are
/// less certain, the less the points tell. This needs a training grid that determines the coefficients
/// ([`GmmFitResult::coefficients_determined`]). A fit of curves with too few points only suits new curves on the
/// same grid; on another one they get wrong clusters without a sign.
///
/// The curves are compared with the clusters by coefficients. If the basis cannot represent the curves well, these
/// also depend on the grid, and on a coarse one many curves can get another cluster, even with more points
/// than basis functions. [`gmm_on_grid`] avoids this if the training curves are still at hand.
///
/// A fit of [`gmm_em`] does not know the training range. The basis then covers the range of
/// `argvals`, and curves on another range than the training curves give wrong clusters without a sign.
///
/// A curve with a NaN or infinite value within the training range, or with such a covariate, belongs to no
/// cluster: its label is `usize::MAX` and its memberships are NaN. The other curves are not affected.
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
    let (projection, points) = project_new_curves(new_data, argvals, nbasis, basis_type, range)?;
    let (features, n_features) =
        coefficient_features(&projection.coefficients, new_covariates, cov_weight);

    let k = result.k;
    let d = result.d;
    if n_features != d {
        return Err(wrong_features(d, n_features, new_covariates));
    }
    let n = features.len();

    let directions = determined_directions(&projection, &points, nbasis, basis_type, result);
    let (resp, _ll) = match directions {
        None => e_step(
            &features,
            &result.means,
            &result.covariances,
            &result.weights,
            k,
            d,
            cov_type,
        ),
        Some(u) => {
            let reduced = reduce_mixture(&features, result, cov_type, &u);
            let (features, means, covariances) = reduced;
            let size = u.ncols();
            let full = CovType::Full;
            e_step(
                &features,
                &means,
                &covariances,
                &result.weights,
                k,
                size,
                full,
            )
        }
    };

    let mut cluster = hard_assignments(&resp, n, k);
    let mut membership = resp_to_membership(&resp, n, k);
    for (i, row) in features.iter().enumerate() {
        if row.iter().any(|v| !v.is_finite()) {
            cluster[i] = NO_LABEL;
            (0..k).for_each(|c| membership[(i, c)] = f64::NAN);
        }
    }

    Ok((cluster, membership))
}
