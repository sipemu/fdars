//! Regression functions for functional data.
//!
//! This module provides functional PCA, PLS, and ridge regression.
//!
//! # Canonical result-field vocabulary (API-01)
//!
//! [`FpcaResult`] defines the canonical vocabulary reused across the crate's FPCA-based
//! result structs:
//!
//! | Field | Meaning |
//! |-------|---------|
//! | `scores` | FPC scores, `n × ncomp` (observations projected onto the component basis) |
//! | `rotation` | Loadings / eigenfunctions, `m × ncomp` (the component basis) |
//! | `mean` | Estimated mean function, length `m` |
//! | `weights` | Integration weights for the functional inner product, length `m` |
//! | `singular_values` | Singular values of the centered data (component scale) |
//! | `centered` | The mean-centered data, `n × m` |
//!
//! Response-carrying result structs (e.g. [`crate::fts::FtsmResult`],
//! [`crate::boosting_regression::BoostFosrResult`], and the FOSR result types) expose the
//! fitted response under the field name `fitted`; this is the accepted canonical name for a
//! fitted-response field across the crate (the historical `fitted_values` spelling is *not*
//! introduced). No field is renamed here — the cross-model unification layer is provided by
//! the [`crate::explain_generic::FpcPredictor`] trait, which abstracts over the concrete
//! result structs so callers need not depend on any single struct's field names. Any future
//! field *rename* would be a breaking change and is deferred to the 1.0-readiness milestone
//! (APIB-01).

use crate::autodiff::Scalar;
use crate::error::FdarError;
use crate::fit_grid::{on_known_grid, FitGrid};
use crate::grid::{fpca_weights, validate_norm_grid};
#[cfg(all(test, feature = "linalg"))]
use crate::helpers::simpsons_weights;
#[cfg(not(feature = "linalg"))]
use crate::linalg::svd_checked;
#[cfg(feature = "linalg")]
use crate::linalg::{check_finite, check_finite_input};
use crate::matrix::FdMatrix;
use crate::new_data::{check_curve_length, nan_scalar};
#[cfg(feature = "linalg")]
use crate::utility::{check_curves, check_length, check_not_negative};
#[cfg(feature = "linalg")]
use anofox_regression::solvers::RidgeRegressor;
#[cfg(feature = "linalg")]
use anofox_regression::{FittedRegressor, Regressor};
#[cfg(feature = "linalg")]
use faer::linalg::solvers::Svd as FaerSvd;
#[cfg(feature = "linalg")]
use faer::MatRef;
// nalgebra SVD is the production path only when `linalg` is disabled, but the
// `linalg`-gated equivalence test also computes a reference nalgebra SVD inline.
#[cfg(any(not(feature = "linalg"), test))]
use nalgebra::SVD;

/// Result of functional PCA.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct FpcaResult {
    /// Singular values
    pub singular_values: Vec<f64>,
    /// Rotation matrix (loadings), m x ncomp
    pub rotation: FdMatrix,
    /// Scores matrix, n x ncomp
    pub scores: FdMatrix,
    /// Mean function
    pub mean: Vec<f64>,
    /// Centered data, n x m
    pub centered: FdMatrix,
    /// Integration weights used for the functional inner product
    pub weights: Vec<f64>,
    /// Evaluation points of the fit (length m). `None` in a result saved by a version without this field.
    #[cfg_attr(feature = "serde", serde(default))]
    pub argvals: Option<Vec<f64>>,
}

impl FpcaResult {
    /// Project new functional data onto the FPC score space.
    ///
    /// Centers the input data by subtracting the mean function estimated
    /// during FPCA, then multiplies by the rotation (loadings) matrix to
    /// obtain FPC scores for the new observations.
    ///
    /// # Arguments
    /// * `data` - Matrix (n_new x m) of new observations
    ///
    /// `data` must be on the grid of the fit; only the number of points is checked. For curves on another
    /// grid use [`project_with_argvals`](Self::project_with_argvals).
    ///
    /// # Errors
    ///
    /// Returns [`FdarError::InvalidDimension`] if the number of columns in
    /// `data` does not match the length of the mean vector (i.e. the number
    /// of evaluation points used during FPCA).
    ///
    /// # Examples
    ///
    /// ```
    /// use fdars_core::matrix::FdMatrix;
    /// use fdars_core::regression::fdata_to_pc;
    ///
    /// let data = FdMatrix::from_column_major(
    ///     (0..50).map(|i| (i as f64 * 0.1).sin()).collect(),
    ///     5, 10,
    /// ).unwrap();
    /// let argvals: Vec<f64> = (0..10).map(|i| i as f64 / 9.0).collect();
    /// let fpca = fdata_to_pc(&data, 3, &argvals).unwrap();
    ///
    /// // Project the original data (scores should match)
    /// let scores = fpca.project(&data).unwrap();
    /// assert_eq!(scores.shape(), (5, 3));
    ///
    /// // Project new data
    /// let new_data = FdMatrix::from_column_major(
    ///     (0..20).map(|i| (i as f64 * 0.2).cos()).collect(),
    ///     2, 10,
    /// ).unwrap();
    /// let new_scores = fpca.project(&new_data).unwrap();
    /// assert_eq!(new_scores.shape(), (2, 3));
    /// ```
    pub fn project(&self, data: &FdMatrix) -> Result<FdMatrix, FdarError> {
        let (n, m) = data.shape();
        let ncomp = self.rotation.ncols();
        if m != self.mean.len() {
            return Err(FdarError::InvalidDimension {
                parameter: "data",
                expected: format!("{} columns", self.mean.len()),
                actual: format!("{m} columns"),
            });
        }

        let mut scores = FdMatrix::zeros(n, ncomp);
        for i in 0..n {
            for k in 0..ncomp {
                let mut sum = 0.0;
                for j in 0..m {
                    sum += (data[(i, j)] - self.mean[j]) * self.rotation[(j, k)] * self.weights[j];
                }
                scores[(i, k)] = sum;
            }
        }
        Ok(scores)
    }

    /// [`project`](Self::project) for curves observed at the points `new_argvals`.
    ///
    /// On the grid of the FPCA the scores are those of `project`, bit for bit. Curves on another grid that
    /// covers it are interpolated linearly at its points; see [`fit_grid`](crate::fit_grid) for the
    /// accuracy.
    ///
    /// # Errors
    ///
    /// As [`curves_on_fit_grid`](crate::fit_grid::curves_on_fit_grid), and if the result does not know its
    /// grid because an older version saved it.
    ///
    /// # Examples
    ///
    /// ```
    /// use fdars_core::matrix::FdMatrix;
    /// use fdars_core::regression::fdata_to_pc;
    ///
    /// // Curves c * t on [0, 4] at 5 points.
    /// let t = [0.0, 1.0, 2.0, 3.0, 4.0];
    /// let line = |c: &[f64], t: &[f64]| {
    ///     let values = t.iter().flat_map(|t| c.iter().map(move |c| c * t)).collect();
    ///     FdMatrix::from_column_major(values, c.len(), t.len()).unwrap()
    /// };
    /// let fpca = fdata_to_pc(&line(&[-1.0, 0.5, 2.0], &t), 1, &t).unwrap();
    ///
    /// // The same new curve at 5 other points gets the same score.
    /// let t_new = [0.0, 0.1, 0.7, 2.5, 4.0];
    /// let a = fpca.project_with_argvals(&line(&[3.0], &t_new), &t_new).unwrap();
    /// let b = fpca.project(&line(&[3.0], &t)).unwrap();
    /// assert!((a[(0, 0)] - b[(0, 0)]).abs() < 1e-12);
    /// ```
    #[must_use = "projection result should not be discarded"]
    pub fn project_with_argvals(
        &self,
        data: &FdMatrix,
        new_argvals: &[f64],
    ) -> Result<FdMatrix, FdarError> {
        let x = on_known_grid(data, new_argvals, self.fit_argvals())?;
        self.project(&x)
    }

    /// Differentiable projection of a single generic curve onto FPC scores.
    ///
    /// Generic-over-[`Scalar`] companion to [`project`](FpcaResult::project):
    /// takes one curve as `&[S]` and returns its `ncomp` FPC scores as `Vec<S>`.
    /// The trained `mean`, `rotation`, and `weights` stay `f64`, so instantiating
    /// at [`Dual`](crate::autodiff::Dual) yields exact forward-mode gradients of
    /// each score w.r.t. the input curve's sample values (see
    /// [`project_scores_generic`] for the closed-form gradient).
    ///
    /// If `curve` does not have the training grid length, the scores and their
    /// gradients are NaN; use [`try_project_generic`](FpcaResult::try_project_generic)
    /// to get an error instead.
    #[must_use]
    pub fn project_generic<S: Scalar>(&self, curve: &[S]) -> Vec<S> {
        project_scores_generic(
            curve,
            &self.mean,
            &self.rotation,
            &self.weights,
            self.rotation.ncols(),
        )
    }

    /// Fallible counterpart of [`project_generic`](FpcaResult::project_generic).
    ///
    /// On valid input it returns exactly the same scores (bit for bit).
    ///
    /// # Errors
    ///
    /// Returns [`FdarError::InvalidDimension`] if `curve` does not have the
    /// training grid length.
    #[must_use = "projection result should not be discarded"]
    pub fn try_project_generic<S: Scalar>(&self, curve: &[S]) -> Result<Vec<S>, FdarError> {
        try_project_scores_generic(
            curve,
            &self.mean,
            &self.rotation,
            &self.weights,
            self.rotation.ncols(),
        )
    }

    /// Reconstruct functional data from FPC scores.
    ///
    /// Computes the approximation of functional data using the first
    /// `ncomp` principal components:
    /// `data[i, j] = mean[j] + sum_k scores[i, k] * rotation[j, k]`
    ///
    /// # Arguments
    /// * `scores` - Score matrix (n x p) where p >= `ncomp`
    /// * `ncomp` - Number of components to use for reconstruction
    ///
    /// # Errors
    ///
    /// Returns [`FdarError::InvalidParameter`] if `ncomp` is zero or exceeds
    /// the number of columns in `scores` or the number of available components
    /// in the rotation matrix.
    ///
    /// # Examples
    ///
    /// ```
    /// use fdars_core::matrix::FdMatrix;
    /// use fdars_core::regression::fdata_to_pc;
    ///
    /// let data = FdMatrix::from_column_major(
    ///     (0..100).map(|i| (i as f64 * 0.1).sin()).collect(),
    ///     10, 10,
    /// ).unwrap();
    /// let argvals: Vec<f64> = (0..10).map(|i| i as f64 / 9.0).collect();
    /// let fpca = fdata_to_pc(&data, 5, &argvals).unwrap();
    ///
    /// // Reconstruct using all 5 components
    /// let recon = fpca.reconstruct(&fpca.scores, 5).unwrap();
    /// assert_eq!(recon.shape(), (10, 10));
    ///
    /// // Reconstruct using fewer components
    /// let recon2 = fpca.reconstruct(&fpca.scores, 2).unwrap();
    /// assert_eq!(recon2.shape(), (10, 10));
    /// ```
    pub fn reconstruct(&self, scores: &FdMatrix, ncomp: usize) -> Result<FdMatrix, FdarError> {
        let (n, p) = scores.shape();
        let m = self.mean.len();
        let max_comp = self.rotation.ncols().min(p);
        if ncomp == 0 {
            return Err(FdarError::InvalidParameter {
                parameter: "ncomp",
                message: "ncomp must be >= 1".to_string(),
            });
        }
        if ncomp > max_comp {
            return Err(FdarError::InvalidParameter {
                parameter: "ncomp",
                message: format!("ncomp={ncomp} exceeds available components ({max_comp})"),
            });
        }

        let mut recon = FdMatrix::zeros(n, m);
        for i in 0..n {
            for j in 0..m {
                let mut val = self.mean[j];
                for k in 0..ncomp {
                    val += scores[(i, k)] * self.rotation[(j, k)];
                }
                recon[(i, j)] = val;
            }
        }
        Ok(recon)
    }
}

/// Project a single generic curve onto trained FPCA loadings, returning scores.
///
/// Differentiable, generic-over-[`Scalar`] companion to
/// [`FpcaResult::project`]. `mean`, `rotation` (`m × ncomp`, column-major), and
/// `weights` come from a trained [`FpcaResult`] and stay `f64`; only `curve` is
/// generic. Instantiated at `f64` it reproduces the `project` scores; at
/// [`Dual`](crate::autodiff::Dual) it yields exact forward-mode gradients.
///
/// The projection is **linear** in the curve values:
/// `score_k = sum_j (curve[j] - mean[j]) * rotation[(j,k)] * weights[j]`, so the
/// gradient is the constant `d(score_k)/d(curve[j]) = rotation[(j,k)] * weights[j]`.
/// The `rotation[(j,k)] * weights[j]` product is folded into a single `f64`
/// before lifting via [`S::from_f64`](Scalar::from_f64), so the analytic
/// gradient is exactly that `f64` constant.
///
/// # Invalid input
///
/// If `curve`, `mean`, `weights` and the rows of `rotation` do not all have the same length, or
/// `ncomp` exceeds the columns of `rotation`, all `ncomp` scores and their gradients are NaN. Use
/// [`try_project_scores_generic`] to get an error instead.
#[must_use]
pub fn project_scores_generic<S: Scalar>(
    curve: &[S],
    mean: &[f64],
    rotation: &FdMatrix,
    weights: &[f64],
    ncomp: usize,
) -> Vec<S> {
    try_project_scores_generic(curve, mean, rotation, weights, ncomp)
        .unwrap_or_else(|_| vec![nan_scalar(curve); ncomp])
}

/// Fallible counterpart of [`project_scores_generic`].
///
/// On valid input it returns exactly the same scores as [`project_scores_generic`] (bit for bit).
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `curve`, `rotation` (rows) or `weights` does not
/// have the length of `mean`, and [`FdarError::InvalidParameter`] if `ncomp` exceeds the number
/// of columns of `rotation`.
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::regression::try_project_scores_generic;
///
/// let rotation = FdMatrix::from_column_major(vec![1.0, 2.0], 2, 1).unwrap();
/// let (mean, weights) = ([0.5, 0.5], [0.5, 0.5]);
/// let s = try_project_scores_generic(&[1.5, 2.5], &mean, &rotation, &weights, 1).unwrap();
/// assert_eq!(s, vec![2.5]); // 1.0 * 1.0 * 0.5 + 2.0 * 2.0 * 0.5
/// assert!(try_project_scores_generic(&[1.5], &mean, &rotation, &weights, 1).is_err());
/// ```
#[must_use = "projection result should not be discarded"]
pub fn try_project_scores_generic<S: Scalar>(
    curve: &[S],
    mean: &[f64],
    rotation: &FdMatrix,
    weights: &[f64],
    ncomp: usize,
) -> Result<Vec<S>, FdarError> {
    let m = mean.len();
    check_curve_length(curve.len(), m, "curve")?;
    check_curve_length(rotation.nrows(), m, "rotation")?;
    check_curve_length(weights.len(), m, "weights")?;
    if ncomp > rotation.ncols() {
        return Err(FdarError::InvalidParameter {
            parameter: "ncomp",
            message: format!(
                "ncomp={ncomp} exceeds available components ({})",
                rotation.ncols()
            ),
        });
    }
    let mut scores = vec![S::zero(); ncomp];
    for (k, score) in scores.iter_mut().enumerate() {
        let mut sum = S::zero();
        for j in 0..m {
            let centered = curve[j] - S::from_f64(mean[j]);
            let w_rot = S::from_f64(rotation[(j, k)] * weights[j]);
            sum += centered * w_rot;
        }
        *score = sum;
    }
    Ok(scores)
}

/// Shared SVD/eigendecomposition sign-DECISION core (CONS-01).
///
/// For column `k` of `col` (an `nrows`-row column-major matrix), returns `true`
/// iff the entry with the largest absolute value is strictly negative — the
/// canonical "make the dominant entry positive" convention. This is the single
/// home for the sign rule: both [`fix_svd_signs`] (FPCA rotation+scores, a
/// two-matrix lockstep flip) and `pace_fpca::eigendecompose_cov` (eigenfunctions
/// only, a single-matrix flip) gate their flips from this decision, so the rule
/// cannot drift between the two sites.
///
/// The max-abs tie-break is `max_by` on `.abs().partial_cmp()` with
/// `unwrap_or(Equal)` and an empty-range fallback of index `0` — preserved
/// verbatim so every call site stays bit-identical.
pub(crate) fn dominant_sign_negative(col: &FdMatrix, k: usize, nrows: usize) -> bool {
    let j_max = (0..nrows)
        .max_by(|&a, &b| {
            col[(a, k)]
                .abs()
                .partial_cmp(&col[(b, k)].abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap_or(0);
    col[(j_max, k)] < 0.0
}

/// Fix sign ambiguity of SVD: for each component k, ensure the element of the
/// rotation column with largest absolute value is positive. Flip both the
/// rotation column and the scores column consistently when negative.
///
/// This deterministic convention must be applied to BOTH the faer and nalgebra
/// SVD paths so that `test_faer_svd_matches_nalgebra` is reproducible.
/// Apply BEFORE the sqrt_weights unscaling loop.
///
/// The sign DECISION is delegated to [`dominant_sign_negative`] (the shared
/// CONS-01 core); this function owns only the two-matrix lockstep flip.
fn fix_svd_signs(rotation: &mut FdMatrix, scores: &mut FdMatrix, ncomp: usize) {
    let m = rotation.nrows();
    let n = scores.nrows();
    for k in 0..ncomp {
        if dominant_sign_negative(rotation, k, m) {
            for j in 0..m {
                rotation[(j, k)] = -rotation[(j, k)];
            }
            for i in 0..n {
                scores[(i, k)] = -scores[(i, k)];
            }
        }
    }
}

/// Center columns of a matrix and return (centered_matrix, column_means).
fn center_columns(data: &FdMatrix) -> (FdMatrix, Vec<f64>) {
    let (n, m) = data.shape();
    let mut centered = FdMatrix::zeros(n, m);
    let mut means = vec![0.0; m];
    for j in 0..m {
        let col = data.column(j);
        let mean = col.iter().sum::<f64>() / n as f64;
        means[j] = mean;
        let out_col = centered.column_mut(j);
        for i in 0..n {
            out_col[i] = col[i] - mean;
        }
    }
    (centered, means)
}

/// Extract rotation (V) and scores (U*S) from SVD results.
#[cfg(any(not(feature = "linalg"), test))]
fn extract_pc_components(
    svd: &SVD<f64, nalgebra::Dyn, nalgebra::Dyn>,
    n: usize,
    m: usize,
    ncomp: usize,
) -> Option<(Vec<f64>, FdMatrix, FdMatrix)> {
    let singular_values: Vec<f64> = svd.singular_values.iter().take(ncomp).copied().collect();

    let v_t = svd.v_t.as_ref()?;
    let mut rotation = FdMatrix::zeros(m, ncomp);
    for k in 0..ncomp {
        for j in 0..m {
            rotation[(j, k)] = v_t[(k, j)];
        }
    }

    let u = svd.u.as_ref()?;
    let mut scores = FdMatrix::zeros(n, ncomp);
    for k in 0..ncomp {
        let sv_k = singular_values[k];
        for i in 0..n {
            scores[(i, k)] = u[(i, k)] * sv_k;
        }
    }

    Some((singular_values, rotation, scores))
}

/// Scale each column of a matrix by the corresponding sqrt(weight).
fn scale_by_sqrt_weights(src: &FdMatrix, sqrt_weights: &[f64], n: usize, m: usize) -> FdMatrix {
    let mut out = src.clone();
    for i in 0..n {
        for j in 0..m {
            out[(i, j)] *= sqrt_weights[j];
        }
    }
    out
}

/// Divide each column of rotation by the corresponding sqrt(weight).
fn unscale_rotation_by_sqrt_weights(
    rotation: &mut FdMatrix,
    sqrt_weights: &[f64],
    ncomp: usize,
    m: usize,
) {
    for k in 0..ncomp {
        for j in 0..m {
            if sqrt_weights[j] > 1e-15 {
                rotation[(j, k)] /= sqrt_weights[j];
            }
        }
    }
}

/// Perform functional PCA via SVD on centered data with integration weights.
///
/// Uses Simpson's-rule weights derived from `argvals` so that the resulting
/// scores represent functional inner products and are invariant to grid
/// density. On grids where Simpson's rule gives a weight that is not positive
/// (neighbouring spacings that differ by a factor of 2 or more), trapezoidal
/// weights are used instead.
///
/// # Arguments
/// * `data` - Matrix (n x m): n observations, m evaluation points
/// * `ncomp` - Number of components to extract
/// * `argvals` - Evaluation grid points (length m)
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has zero rows or zero
/// columns, or if `argvals.len() != m`.
/// Returns [`FdarError::InvalidParameter`] if `ncomp` is zero.
/// Returns [`FdarError::ComputationFailed`] if `data` or `argvals` contain NaN or
/// infinite values (or the centered, weighted data are not finite, e.g. for a
/// decreasing grid), or if the SVD fails to produce U or V_t matrices.
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::regression::fdata_to_pc;
///
/// // 5 curves, each evaluated at 10 points
/// let data = FdMatrix::from_column_major(
///     (0..50).map(|i| (i as f64 * 0.1).sin()).collect(),
///     5, 10,
/// ).unwrap();
/// let argvals: Vec<f64> = (0..10).map(|i| i as f64 / 9.0).collect();
/// let result = fdata_to_pc(&data, 3, &argvals).unwrap();
/// assert_eq!(result.scores.shape(), (5, 3));
/// assert_eq!(result.rotation.shape(), (10, 3));
/// assert_eq!(result.mean.len(), 10);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fdata_to_pc(
    data: &FdMatrix,
    ncomp: usize,
    argvals: &[f64],
) -> Result<FpcaResult, FdarError> {
    let (n, m) = data.shape();
    if n == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "n > 0 rows".to_string(),
            actual: format!("n = {n}"),
        });
    }
    if m == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "m > 0 columns".to_string(),
            actual: format!("m = {m}"),
        });
    }
    if argvals.len() != m {
        return Err(FdarError::InvalidDimension {
            parameter: "argvals",
            expected: format!("{m} elements"),
            actual: format!("{} elements", argvals.len()),
        });
    }
    if ncomp < 1 {
        return Err(FdarError::InvalidParameter {
            parameter: "ncomp",
            message: format!("ncomp must be >= 1, got {ncomp}"),
        });
    }

    let ncomp = ncomp.min(n).min(m);
    let (centered, means) = center_columns(data);

    // Compute integration weights for functional inner product
    let weights = fpca_weights(argvals);
    let sqrt_weights: Vec<f64> = weights.iter().map(|w| w.sqrt()).collect();

    // Scale centered data by sqrt(weights) for weighted SVD
    let weighted = scale_by_sqrt_weights(&centered, &sqrt_weights, n, m);

    // Feature-gated SVD: faer thin_svd (zero-copy MatRef) under `linalg`,
    // retained nalgebra path under `cfg(not(feature = "linalg"))`.
    #[cfg(feature = "linalg")]
    let (singular_values, mut rotation, mut scores) = {
        // faer's result is undefined for NaN.
        check_finite(weighted.as_slice(), n, "fdata_to_pc SVD")?;
        let mat_ref = MatRef::<f64>::from_column_major_slice(weighted.as_slice(), n, m);
        let svd = FaerSvd::new_thin(mat_ref).map_err(|_| FdarError::ComputationFailed {
            operation: "SVD (faer)",
            detail:
                "faer thin_svd failed; try reducing ncomp or check for zero-variance columns in the data"
                    .to_string(),
        })?;
        let s_col = svd.S().column_vector();
        let singular_values: Vec<f64> = s_col.iter().take(ncomp).copied().collect();
        // faer V is m×ncomp (right singular vectors in columns — not transposed)
        // rotation[(j, k)] = V[(j, k)] directly (un-transposed, unlike nalgebra v_t[(k,j)])
        let mut rotation = FdMatrix::zeros(m, ncomp);
        for k in 0..ncomp {
            for j in 0..m {
                rotation[(j, k)] = svd.V()[(j, k)];
            }
        }
        // faer U is n×ncomp; scores = U * diag(S)
        let mut scores = FdMatrix::zeros(n, ncomp);
        for k in 0..ncomp {
            let sv_k = singular_values[k];
            for i in 0..n {
                scores[(i, k)] = svd.U()[(i, k)] * sv_k;
            }
        }
        (singular_values, rotation, scores)
    };

    #[cfg(not(feature = "linalg"))]
    let (singular_values, mut rotation, mut scores) = {
        let svd = svd_checked(weighted.to_dmatrix(), true, true, "fdata_to_pc SVD")?;
        let (sv, rot, sc) =
            extract_pc_components(&svd, n, m, ncomp).ok_or_else(|| FdarError::ComputationFailed {
                operation: "SVD",
                detail: "failed to extract U or V_t from SVD decomposition; try reducing ncomp or check for zero-variance columns in the data".to_string(),
            })?;
        (sv, rot, sc)
    };

    // Reconcile singular-vector signs: apply BEFORE the sqrt_weights unscaling loop.
    // Covers both cfg branches via a single shared call site.
    fix_svd_signs(&mut rotation, &mut scores, ncomp);

    // Unscale loadings: divide by sqrt(weights) to get actual eigenfunctions
    unscale_rotation_by_sqrt_weights(&mut rotation, &sqrt_weights, ncomp, m);

    Ok(FpcaResult {
        singular_values,
        rotation,
        scores,
        mean: means,
        centered,
        weights,
        argvals: Some(argvals.to_vec()),
    })
}

/// Result of a functional PLS decomposition, see [`fdata_to_pls`].
///
/// All inner products are L2 integrals with the weights `d = integration_weights`. In terms of
/// matrices the decomposition is standard PLS on the centered curves times `sqrt(d)`, with weights
/// and loadings divided by `sqrt(d)`.
///
/// If the curves or the response are used up before `ncomp` components are found, the columns of the
/// remaining components are zero in `weights`, `scores` and `loadings`.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct PlsResult {
    /// Weight functions `w_k(t)`, m x ncomp, with `∫ w_k² = 1`.
    ///
    /// `w_k` belongs to the curves that are left when the components before it are removed. The
    /// coefficient function of a regression on the scores is therefore not `Σ c_k w_k(t)`;
    /// [`fregre_pls`](crate::scalar_on_function::fregre_pls) returns it as `beta_t`.
    pub weights: FdMatrix,
    /// Score vectors `t_k`, n x ncomp, orthogonal to each other: `t_k = ∫ x_k(t) w_k(t) dt` with the
    /// curves `x_k` that are left when the components before it are removed
    pub scores: FdMatrix,
    /// Loading functions `p_k(t)`, m x ncomp: the coefficients of the centered curves on the scores,
    /// so that `Σ_k t_k p_k(t)` is the part of the curves that the components describe
    pub loadings: FdMatrix,
    /// Column means of the training data, length m
    pub x_means: Vec<f64>,
    /// Integration weights for the functional inner product
    pub integration_weights: Vec<f64>,
    /// Evaluation points of the fit (length m). `None` in a result saved by a version without this field.
    #[cfg_attr(feature = "serde", serde(default))]
    pub argvals: Option<Vec<f64>>,
}

impl PlsResult {
    /// Project new functional data onto the PLS score space.
    ///
    /// Centers the input data by subtracting the column means estimated
    /// during PLS fitting, then iteratively projects and deflates through
    /// each PLS component using the stored weight and loading vectors.
    ///
    /// # Arguments
    /// * `data` - Matrix (n_new x m) of new observations
    ///
    /// `data` must be on the grid of the fit; only the number of points is checked. For curves on another
    /// grid use [`project_with_argvals`](Self::project_with_argvals).
    ///
    /// # Errors
    ///
    /// Returns [`FdarError::InvalidDimension`] if the number of columns in
    /// `data` does not match the number of predictor variables used during
    /// PLS fitting.
    ///
    /// # Examples
    ///
    /// ```
    /// use fdars_core::matrix::FdMatrix;
    /// use fdars_core::regression::fdata_to_pls;
    ///
    /// let x = FdMatrix::from_column_major(
    ///     (0..100).map(|i| (i as f64 * 0.1).sin()).collect(),
    ///     10, 10,
    /// ).unwrap();
    /// let y: Vec<f64> = (0..10).map(|i| i as f64 * 0.5).collect();
    /// let argvals: Vec<f64> = (0..10).map(|i| i as f64 / 9.0).collect();
    /// let pls = fdata_to_pls(&x, &y, 3, &argvals).unwrap();
    ///
    /// // Project the original data
    /// let scores = pls.project(&x).unwrap();
    /// assert_eq!(scores.shape(), (10, 3));
    ///
    /// // Project new data
    /// let new_x = FdMatrix::from_column_major(
    ///     (0..20).map(|i| (i as f64 * 0.2).cos()).collect(),
    ///     2, 10,
    /// ).unwrap();
    /// let new_scores = pls.project(&new_x).unwrap();
    /// assert_eq!(new_scores.shape(), (2, 3));
    /// ```
    pub fn project(&self, data: &FdMatrix) -> Result<FdMatrix, FdarError> {
        let (n, m) = data.shape();
        let ncomp = self.weights.ncols();
        if m != self.x_means.len() {
            return Err(FdarError::InvalidDimension {
                parameter: "data",
                expected: format!("{} columns", self.x_means.len()),
                actual: format!("{m} columns"),
            });
        }

        // Center data
        let mut x_cen = FdMatrix::zeros(n, m);
        for j in 0..m {
            for i in 0..n {
                x_cen[(i, j)] = data[(i, j)] - self.x_means[j];
            }
        }

        // Iteratively project and deflate through each component
        let mut scores = FdMatrix::zeros(n, ncomp);
        for k in 0..ncomp {
            // Compute scores: t = X_cen * W * w_k (weighted inner product)
            for i in 0..n {
                let mut sum = 0.0;
                for j in 0..m {
                    sum += x_cen[(i, j)] * self.weights[(j, k)] * self.integration_weights[j];
                }
                scores[(i, k)] = sum;
            }

            // Deflate: X_cen -= t * p_k'
            for j in 0..m {
                let p_jk = self.loadings[(j, k)];
                for i in 0..n {
                    x_cen[(i, j)] -= scores[(i, k)] * p_jk;
                }
            }
        }

        Ok(scores)
    }

    /// [`project`](Self::project) for curves observed at the points `new_argvals`.
    ///
    /// On the grid of the fit the scores are those of `project`, bit for bit. Curves on another grid that
    /// covers it are interpolated linearly at its points; see [`fit_grid`](crate::fit_grid) for the
    /// accuracy.
    ///
    /// # Errors
    ///
    /// As [`curves_on_fit_grid`](crate::fit_grid::curves_on_fit_grid), and if the result does not know its
    /// grid because an older version saved it.
    ///
    /// # Examples
    ///
    /// ```
    /// use fdars_core::matrix::FdMatrix;
    /// use fdars_core::regression::fdata_to_pls;
    ///
    /// // Curves c * t on [0, 4] at 5 points.
    /// let t = [0.0, 1.0, 2.0, 3.0, 4.0];
    /// let line = |c: &[f64], t: &[f64]| {
    ///     let values = t.iter().flat_map(|t| c.iter().map(move |c| c * t)).collect();
    ///     FdMatrix::from_column_major(values, c.len(), t.len()).unwrap()
    /// };
    /// let pls = fdata_to_pls(&line(&[-1.0, 0.5, 2.0], &t), &[0.0, 1.0, 3.0], 1, &t).unwrap();
    ///
    /// // The same new curve at 5 other points gets the same score.
    /// let t_new = [0.0, 0.1, 0.7, 2.5, 4.0];
    /// let a = pls.project_with_argvals(&line(&[3.0], &t_new), &t_new).unwrap();
    /// let b = pls.project(&line(&[3.0], &t)).unwrap();
    /// assert!((a[(0, 0)] - b[(0, 0)]).abs() < 1e-12);
    /// ```
    #[must_use = "projection result should not be discarded"]
    pub fn project_with_argvals(
        &self,
        data: &FdMatrix,
        new_argvals: &[f64],
    ) -> Result<FdMatrix, FdarError> {
        let x = on_known_grid(data, new_argvals, self.fit_argvals())?;
        self.project(&x)
    }

    /// Number of components before the data were used up; the columns after them are zero.
    pub(crate) fn n_used(&self) -> usize {
        (0..self.weights.ncols())
            .take_while(|&k| self.weights.column(k).iter().any(|&w| w != 0.0))
            .count()
    }

    /// Coefficient function `β(t) = Σ_k c_k r_k(t)` of a linear function of the scores.
    ///
    /// The scores are `t_k = ∫ x_cen r_k` with `R = W (P' D W)^-1`: `r_k` is `w_k` minus the parts that
    /// the removal of the earlier components takes away from the curves.
    pub(crate) fn coefficient_function(&self, coefficients: &[f64]) -> Vec<f64> {
        let m = self.weights.nrows();
        let mut rotation: Vec<Vec<f64>> = Vec::with_capacity(coefficients.len());
        let mut beta = vec![0.0; m];
        for (k, &c) in coefficients.iter().enumerate() {
            let w = self.weights.column(k);
            let mut r = w.to_vec();
            for (i, earlier) in rotation.iter().enumerate() {
                let p = self.loadings.column(i);
                let pw: f64 = (0..m)
                    .map(|j| p[j] * self.integration_weights[j] * w[j])
                    .sum();
                for j in 0..m {
                    r[j] -= pw * earlier[j];
                }
            }
            for j in 0..m {
                beta[j] += c * r[j];
            }
            rotation.push(r);
        }
        beta
    }
}

/// Unnormalized PLS weight function: w = X'y, the direction of the largest covariance with y
/// among all functions with the same L2 norm.
fn pls_compute_weights(x_cen: &FdMatrix, y_cen: &[f64]) -> Vec<f64> {
    (0..x_cen.ncols())
        .map(|j| x_cen.column(j).iter().zip(y_cen).map(|(x, y)| x * y).sum())
        .collect()
}

/// Compute PLS scores: t = X * W * w (weighted inner product)
fn pls_compute_scores(x_cen: &FdMatrix, w: &[f64], int_w: &[f64]) -> Vec<f64> {
    let (n, m) = x_cen.shape();
    (0..n)
        .map(|i| {
            let mut sum = 0.0;
            for j in 0..m {
                sum += x_cen[(i, j)] * w[j] * int_w[j];
            }
            sum
        })
        .collect()
}

/// Compute PLS loadings: p = X't / (t't), the regression of the curves on the score.
///
/// Without integration weights, so that `t p'` is the part of X along t.
fn pls_compute_loadings(x_cen: &FdMatrix, t: &[f64], t_norm_sq: f64) -> Vec<f64> {
    (0..x_cen.ncols())
        .map(|j| {
            let sum: f64 = x_cen.column(j).iter().zip(t).map(|(x, t)| x * t).sum();
            sum / t_norm_sq
        })
        .collect()
}

/// Deflate X by removing the rank-1 component t * p'
fn pls_deflate_x(x_cen: &mut FdMatrix, t: &[f64], p: &[f64]) {
    let (n, m) = x_cen.shape();
    for j in 0..m {
        for i in 0..n {
            x_cen[(i, j)] -= t[i] * p[j];
        }
    }
}

/// L2 norm of a set of curves: `sqrt(Σ_i ∫ x_i²)`.
fn pls_curves_norm(x: &FdMatrix, int_w: &[f64]) -> f64 {
    let column = |j: usize| x.column(j).iter().map(|v| v * v).sum::<f64>();
    let sum: f64 = int_w.iter().enumerate().map(|(j, d)| d * column(j)).sum();
    sum.sqrt()
}

/// X or y counts as used up if the covariance with y is below this multiple of the size of the data.
const PLS_RANK_TOLERANCE: f64 = 1e-12;

/// Curves and response during the NIPALS iteration.
struct PlsState {
    x_cen: FdMatrix,
    y_cen: Vec<f64>,
    /// Norms of the data before centering, which determine the size of the rounding errors
    x_size: f64,
    y_size: f64,
}

/// Execute one NIPALS step: compute weight, score and loading, and remove the component from X and y.
///
/// Returns `None` if no component is left.
fn pls_nipals_step(state: &mut PlsState, int_w: &[f64]) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let mut w = pls_compute_weights(&state.x_cen, &state.y_cen);
    let w_norm = (w.iter().zip(int_w).map(|(w, d)| d * w * w).sum::<f64>()).sqrt();

    // X has rounding errors of the order x_size and y of the order y_size. What they contribute to
    // X'y is the scale here, so this holds for X used up, y used up, and y orthogonal to X.
    let x_norm = pls_curves_norm(&state.x_cen, int_w);
    let y_norm = state.y_cen.iter().map(|y| y * y).sum::<f64>().sqrt();
    let rounding = state.x_size * y_norm + x_norm * state.y_size;
    if w_norm <= PLS_RANK_TOLERANCE * rounding {
        return None;
    }
    for wj in &mut w {
        *wj /= w_norm;
    }

    let t = pls_compute_scores(&state.x_cen, &w, int_w);
    let t_norm_sq: f64 = t.iter().map(|&ti| ti * ti).sum();
    let p = pls_compute_loadings(&state.x_cen, &t, t_norm_sq);

    pls_deflate_x(&mut state.x_cen, &t, &p);
    let t_y: f64 = t.iter().zip(&state.y_cen).map(|(&ti, &yi)| ti * yi).sum();
    let q = t_y / t_norm_sq;
    for (yi, ti) in state.y_cen.iter_mut().zip(&t) {
        *yi -= ti * q;
    }
    Some((w, t, p))
}

/// Functional PLS with a scalar response, by the NIPALS algorithm.
///
/// Component k is the function `w_k` with `∫ w_k² = 1` whose score `∫ x(t) w_k(t) dt` has the largest
/// covariance with y, for the centered curves without the components before it. This is standard PLS
/// on the curves times the root of the integration weights, so the result does not depend on how
/// densely the grid covers the domain (up to the error of the integration rule).
///
/// At most `min(n, m)` components are returned. Centered curves have at most `n - 1`, and fewer if
/// they are linear combinations of a few functions or if y is already explained. The result
/// keeps its shape in this case, and the columns of the missing components are zero.
///
/// # Arguments
/// * `data` - Matrix (n x m): n observations, m evaluation points
/// * `y` - Response vector (length n)
/// * `ncomp` - Number of components to extract
/// * `argvals` - Evaluation grid points (length m)
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has zero rows or zero
/// columns, if `y.len()` does not equal the number of rows in `data`,
/// or if `argvals.len() != m`.
/// Returns [`FdarError::InvalidParameter`] if `ncomp` is zero, or if `argvals` is not finite and
/// increasing.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fdata_to_pls(
    data: &FdMatrix,
    y: &[f64],
    ncomp: usize,
    argvals: &[f64],
) -> Result<PlsResult, FdarError> {
    let (n, m) = data.shape();
    if n == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "n > 0 rows".to_string(),
            actual: format!("n = {n}"),
        });
    }
    if m == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "m > 0 columns".to_string(),
            actual: format!("m = {m}"),
        });
    }
    if y.len() != n {
        return Err(FdarError::InvalidDimension {
            parameter: "y",
            expected: format!("length {n}"),
            actual: format!("length {}", y.len()),
        });
    }
    validate_norm_grid(argvals, m, "argvals")?;
    if ncomp < 1 {
        return Err(FdarError::InvalidParameter {
            parameter: "ncomp",
            message: format!("ncomp must be >= 1, got {ncomp}"),
        });
    }

    let ncomp = ncomp.min(n).min(m);

    // Compute integration weights
    let int_w = fpca_weights(argvals);

    // Center X and y
    let x_means: Vec<f64> = (0..m)
        .map(|j| {
            let col = data.column(j);
            let sum: f64 = col.iter().sum();
            sum / n as f64
        })
        .collect();

    let y_mean: f64 = y.iter().sum::<f64>() / n as f64;

    let mut x_cen = FdMatrix::zeros(n, m);
    for j in 0..m {
        for i in 0..n {
            x_cen[(i, j)] = data[(i, j)] - x_means[j];
        }
    }

    let mut state = PlsState {
        x_size: pls_curves_norm(data, &int_w),
        y_size: y.iter().map(|y| y * y).sum::<f64>().sqrt(),
        x_cen,
        y_cen: y.iter().map(|&yi| yi - y_mean).collect(),
    };

    let mut weights = FdMatrix::zeros(m, ncomp);
    let mut scores = FdMatrix::zeros(n, ncomp);
    let mut loadings = FdMatrix::zeros(m, ncomp);

    // NIPALS algorithm
    for k in 0..ncomp {
        let Some((w, t, p)) = pls_nipals_step(&mut state, &int_w) else {
            break;
        };
        weights.column_mut(k).copy_from_slice(&w);
        scores.column_mut(k).copy_from_slice(&t);
        loadings.column_mut(k).copy_from_slice(&p);
    }

    Ok(PlsResult {
        weights,
        scores,
        loadings,
        x_means,
        integration_weights: int_w,
        argvals: Some(argvals.to_vec()),
    })
}

/// Result of ridge regression fit.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
#[cfg(feature = "linalg")]
pub struct RidgeResult {
    /// Coefficients
    pub coefficients: Vec<f64>,
    /// Intercept
    pub intercept: f64,
    /// Fitted values
    pub fitted_values: Vec<f64>,
    /// Residuals
    pub residuals: Vec<f64>,
    /// R-squared
    pub r_squared: f64,
    /// Lambda used
    pub lambda: f64,
    /// Error message if any
    pub error: Option<String>,
}

/// Fit ridge regression.
///
/// # Arguments
/// * `x` - Predictor matrix (n x m)
/// * `y` - Response vector
/// * `lambda` - Regularization parameter
/// * `with_intercept` - Whether to include intercept
///
/// Mismatched sizes, NaN or infinite `x`, `y` or `lambda`, a negative `lambda` and a failed fit
/// make every number NaN, with the reason in [`RidgeResult::error`].
/// [`try_ridge_regression_fit`] returns an error instead.
#[cfg(feature = "linalg")]
#[must_use = "expensive computation whose result should not be discarded"]
pub fn ridge_regression_fit(
    x: &FdMatrix,
    y: &[f64],
    lambda: f64,
    with_intercept: bool,
) -> RidgeResult {
    try_ridge_regression_fit(x, y, lambda, with_intercept).unwrap_or_else(|e| RidgeResult {
        coefficients: vec![f64::NAN; x.ncols()],
        intercept: f64::NAN,
        fitted_values: vec![f64::NAN; x.nrows()],
        residuals: vec![f64::NAN; x.nrows()],
        r_squared: f64::NAN,
        lambda,
        error: Some(e.to_string()),
    })
}

/// Fallible counterpart of [`ridge_regression_fit`]: same fit on valid input, with
/// [`RidgeResult::error`] always `None`.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if `x` is empty or `y` has not one value per row.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite, or `lambda` is negative.
/// * [`FdarError::ComputationFailed`] if the solver fails.
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::regression::{ridge_regression_fit, try_ridge_regression_fit};
///
/// let x = FdMatrix::from_column_major(vec![0.0, 1.0, 2.0, 3.0], 4, 1).unwrap();
/// let y = [1.0, 3.0, 5.0, 7.0];
/// let fit = try_ridge_regression_fit(&x, &y, 1e-9, true).unwrap();
/// assert!((fit.coefficients[0] - 2.0).abs() < 1e-6);
///
/// assert!(try_ridge_regression_fit(&x, &y[..3], 1e-9, true).is_err());
/// assert!(ridge_regression_fit(&x, &y[..3], 1e-9, true).intercept.is_nan());
/// ```
#[cfg(feature = "linalg")]
#[must_use = "expensive computation whose result should not be discarded"]
pub fn try_ridge_regression_fit(
    x: &FdMatrix,
    y: &[f64],
    lambda: f64,
    with_intercept: bool,
) -> Result<RidgeResult, FdarError> {
    let (n, m) = x.shape();
    // The solver panics or returns NaN coefficients on non-finite input.
    check_curves(x, 1, "x")?;
    check_length(y.len(), n, "y")?;
    check_finite_input(y, "y")?;
    check_not_negative(lambda, "lambda")?;

    // Convert to faer Mat format
    let x_faer = faer::Mat::from_fn(n, m, |i, j| x[(i, j)]);
    let y_faer = faer::Col::from_fn(n, |i| y[i]);

    // Build and fit the ridge regressor
    let regressor = RidgeRegressor::builder()
        .with_intercept(with_intercept)
        .lambda(lambda)
        .build();

    let fitted = regressor
        .fit(&x_faer, &y_faer)
        .map_err(|e| FdarError::ComputationFailed {
            operation: "ridge regression",
            detail: format!("{e:?}"),
        })?;

    // Extract coefficients
    let coefs = fitted.coefficients();
    let coefficients: Vec<f64> = (0..coefs.nrows()).map(|i| coefs[i]).collect();

    // Get intercept
    let intercept = fitted.intercept().unwrap_or(0.0);

    // Compute fitted values
    let mut fitted_values = vec![0.0; n];
    for i in 0..n {
        let mut pred = intercept;
        for j in 0..m {
            pred += x[(i, j)] * coefficients[j];
        }
        fitted_values[i] = pred;
    }

    // Compute residuals
    let residuals: Vec<f64> = y
        .iter()
        .zip(fitted_values.iter())
        .map(|(&yi, &yhat)| yi - yhat)
        .collect();

    // Compute R-squared
    let y_mean: f64 = y.iter().sum::<f64>() / n as f64;
    let ss_tot: f64 = y.iter().map(|&yi| (yi - y_mean).powi(2)).sum();
    let ss_res: f64 = residuals.iter().map(|&r| r.powi(2)).sum();
    let r_squared =
        crate::linalg::r_squared_unless_constant(ss_res, ss_tot, crate::linalg::sum_of_squares(y));

    Ok(RidgeResult {
        coefficients,
        intercept,
        fitted_values,
        residuals,
        r_squared,
        lambda,
        error: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// Generate functional data with known structure for testing
    fn generate_test_fdata(n: usize, m: usize) -> (FdMatrix, Vec<f64>) {
        let t: Vec<f64> = (0..m).map(|j| j as f64 / (m - 1) as f64).collect();

        // Create n curves: sine waves with varying phase
        let mut data = FdMatrix::zeros(n, m);
        for i in 0..n {
            let phase = (i as f64 / n as f64) * PI;
            for j in 0..m {
                data[(i, j)] = (2.0 * PI * t[j] + phase).sin();
            }
        }

        (data, t)
    }

    // ============== FPCA tests ==============

    #[test]
    fn test_fdata_to_pc_1d_basic() {
        let n = 20;
        let m = 50;
        let ncomp = 3;
        let (data, t) = generate_test_fdata(n, m);

        let result = fdata_to_pc(&data, ncomp, &t);
        assert!(result.is_ok());

        let fpca = result.unwrap();
        assert_eq!(fpca.singular_values.len(), ncomp);
        assert_eq!(fpca.rotation.shape(), (m, ncomp));
        assert_eq!(fpca.scores.shape(), (n, ncomp));
        assert_eq!(fpca.mean.len(), m);
        assert_eq!(fpca.centered.shape(), (n, m));
    }

    #[test]
    fn test_fdata_to_pc_1d_singular_values_decreasing() {
        let n = 20;
        let m = 50;
        let ncomp = 5;
        let (data, t) = generate_test_fdata(n, m);

        let fpca = fdata_to_pc(&data, ncomp, &t).unwrap();

        // Singular values should be in decreasing order
        for i in 1..fpca.singular_values.len() {
            assert!(
                fpca.singular_values[i] <= fpca.singular_values[i - 1] + 1e-10,
                "Singular values should be decreasing"
            );
        }
    }

    #[test]
    fn test_fdata_to_pc_1d_centered_has_zero_mean() {
        let n = 20;
        let m = 50;
        let (data, t) = generate_test_fdata(n, m);

        let fpca = fdata_to_pc(&data, 3, &t).unwrap();

        // Column means of centered data should be zero
        for j in 0..m {
            let col_mean: f64 = (0..n).map(|i| fpca.centered[(i, j)]).sum::<f64>() / n as f64;
            assert!(
                col_mean.abs() < 1e-10,
                "Centered data should have zero column mean"
            );
        }
    }

    #[test]
    fn test_fdata_to_pc_1d_ncomp_limits() {
        let n = 10;
        let m = 50;
        let (data, t) = generate_test_fdata(n, m);

        // Request more components than n - should cap at n
        let fpca = fdata_to_pc(&data, 20, &t).unwrap();
        assert!(fpca.singular_values.len() <= n);
    }

    #[test]
    fn test_fdata_to_pc_1d_invalid_input() {
        // Empty data
        let empty = FdMatrix::zeros(0, 50);
        let t50: Vec<f64> = (0..50).map(|i| i as f64 / 49.0).collect();
        let result = fdata_to_pc(&empty, 3, &t50);
        assert!(result.is_err());

        // Zero components
        let (data, t) = generate_test_fdata(10, 50);
        let result = fdata_to_pc(&data, 0, &t);
        assert!(result.is_err());
    }

    #[test]
    fn test_fdata_to_pc_1d_reconstruction() {
        let n = 10;
        let m = 30;
        let (data, t) = generate_test_fdata(n, m);

        // Use all components for perfect reconstruction
        let ncomp = n.min(m);
        let fpca = fdata_to_pc(&data, ncomp, &t).unwrap();

        // Reconstruct: X_centered = scores * rotation^T
        for i in 0..n {
            for j in 0..m {
                let mut reconstructed = 0.0;
                for k in 0..ncomp {
                    let score = fpca.scores[(i, k)];
                    let loading = fpca.rotation[(j, k)];
                    reconstructed += score * loading;
                }
                let original_centered = fpca.centered[(i, j)];
                assert!(
                    (reconstructed - original_centered).abs() < 0.1,
                    "Reconstruction error at ({}, {}): {} vs {}",
                    i,
                    j,
                    reconstructed,
                    original_centered
                );
            }
        }
    }

    /// Numerical equivalence: under `linalg` the faer thin_svd path must match
    /// the retained nalgebra path within `1e-8·σ₁` on significant components.
    /// Near-zero (noise) components are excluded — their singular vectors are
    /// numerically ambiguous and legitimately differ between backends.
    #[cfg(all(test, feature = "linalg"))]
    #[test]
    fn test_faer_svd_matches_nalgebra() {
        let n = 30;
        let m = 40;
        let ncomp = 5;
        let (data, t) = generate_test_fdata(n, m);

        // faer path (active under `linalg`)
        let faer = fdata_to_pc(&data, ncomp, &t).unwrap();

        // Reference: reproduce the nalgebra path inline, running through the
        // identical center → sqrt(weights) scale → SVD → fix_svd_signs →
        // unscale sequence so both use the same sign convention.
        let ncomp_eff = ncomp.min(n).min(m);
        let (_centered, _means) = center_columns(&data);
        let weights = simpsons_weights(&t);
        let sqrt_weights: Vec<f64> = weights.iter().map(|w| w.sqrt()).collect();
        let mut weighted = _centered.clone();
        for i in 0..n {
            for j in 0..m {
                weighted[(i, j)] *= sqrt_weights[j];
            }
        }
        let svd = nalgebra::SVD::new(weighted.to_dmatrix(), true, true);
        let (ref_sv, mut ref_rotation, mut ref_scores) =
            extract_pc_components(&svd, n, m, ncomp_eff).unwrap();
        fix_svd_signs(&mut ref_rotation, &mut ref_scores, ncomp_eff);
        for k in 0..ncomp_eff {
            for j in 0..m {
                if sqrt_weights[j] > 1e-15 {
                    ref_rotation[(j, k)] /= sqrt_weights[j];
                }
            }
        }

        // Compare per significant component (sv[k] >= 1e-8 * sv[0]).
        let s1 = faer.singular_values[0];
        let tol = 1e-8 * s1;
        for k in 0..ncomp_eff {
            if faer.singular_values[k] < 1e-8 * s1 {
                continue; // noise component — excluded
            }
            assert!(
                (faer.singular_values[k] - ref_sv[k]).abs() < tol,
                "singular_value[{k}] mismatch: faer={}, nalgebra={}",
                faer.singular_values[k],
                ref_sv[k]
            );
            for j in 0..m {
                assert!(
                    (faer.rotation[(j, k)] - ref_rotation[(j, k)]).abs() < tol,
                    "rotation[{j},{k}] mismatch: faer={}, nalgebra={}",
                    faer.rotation[(j, k)],
                    ref_rotation[(j, k)]
                );
            }
            for i in 0..n {
                assert!(
                    (faer.scores[(i, k)] - ref_scores[(i, k)]).abs() < tol,
                    "scores[{i},{k}] mismatch: faer={}, nalgebra={}",
                    faer.scores[(i, k)],
                    ref_scores[(i, k)]
                );
            }
        }
    }

    // ============== PLS tests ==============

    #[test]
    fn test_fdata_to_pls_1d_basic() {
        let n = 20;
        let m = 30;
        let ncomp = 3;
        let (x, t) = generate_test_fdata(n, m);

        // Create y with some relationship to x
        let y: Vec<f64> = (0..n).map(|i| (i as f64 / n as f64) + 0.1).collect();

        let result = fdata_to_pls(&x, &y, ncomp, &t);
        assert!(result.is_ok());

        let pls = result.unwrap();
        assert_eq!(pls.weights.shape(), (m, ncomp));
        assert_eq!(pls.scores.shape(), (n, ncomp));
        assert_eq!(pls.loadings.shape(), (m, ncomp));
    }

    #[test]
    fn test_fdata_to_pls_1d_weights_normalized() {
        let n = 20;
        let m = 30;
        let ncomp = 2;
        let (x, t) = generate_test_fdata(n, m);
        let y: Vec<f64> = (0..n).map(|i| i as f64).collect();

        let pls = fdata_to_pls(&x, &y, ncomp, &t).unwrap();

        // Weight functions have L2 norm 1: the integral of w_k^2, not the sum over grid points
        for k in 0..ncomp {
            let norm: f64 = (0..m)
                .map(|j| pls.integration_weights[j] * pls.weights[(j, k)].powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(
                (norm - 1.0).abs() < 1e-12,
                "Weight vector {} should be unit norm, got {}",
                k,
                norm
            );
        }
    }

    #[test]
    fn test_fdata_to_pls_1d_invalid_input() {
        let (x, t) = generate_test_fdata(10, 30);

        // Wrong y length
        let result = fdata_to_pls(&x, &[0.0; 5], 2, &t);
        assert!(result.is_err());

        // Zero components
        let y = vec![0.0; 10];
        let result = fdata_to_pls(&x, &y, 0, &t);
        assert!(result.is_err());
    }

    // ============== Ridge regression tests ==============

    #[cfg(feature = "linalg")]
    #[test]
    fn test_ridge_regression_fit_basic() {
        let n = 50;
        let m = 5;

        // Create X with known structure
        let mut x = FdMatrix::zeros(n, m);
        for i in 0..n {
            for j in 0..m {
                x[(i, j)] = (i as f64 + j as f64) / (n + m) as f64;
            }
        }

        // Create y = sum of x columns + noise
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let mut sum = 0.0;
                for j in 0..m {
                    sum += x[(i, j)];
                }
                sum + 0.01 * (i as f64 % 10.0)
            })
            .collect();

        let result = ridge_regression_fit(&x, &y, 0.1, true);

        assert!(result.error.is_none(), "Ridge should fit without error");
        assert_eq!(result.coefficients.len(), m);
        assert_eq!(result.fitted_values.len(), n);
        assert_eq!(result.residuals.len(), n);
    }

    #[cfg(feature = "linalg")]
    #[test]
    fn test_ridge_regression_fit_r_squared() {
        let n = 50;
        let m = 3;

        let x = FdMatrix::from_column_major(
            (0..n * m).map(|i| i as f64 / (n * m) as f64).collect(),
            n,
            m,
        )
        .unwrap();
        let y: Vec<f64> = (0..n).map(|i| i as f64 / n as f64).collect();

        let result = ridge_regression_fit(&x, &y, 0.01, true);

        assert!(
            result.r_squared > 0.5,
            "R-squared should be high, got {}",
            result.r_squared
        );
        assert!(result.r_squared <= 1.0 + 1e-10, "R-squared should be <= 1");
    }

    #[cfg(feature = "linalg")]
    #[test]
    fn test_ridge_regression_fit_regularization() {
        let n = 30;
        let m = 10;

        let x = FdMatrix::from_column_major(
            (0..n * m)
                .map(|i| ((i * 17) % 100) as f64 / 100.0)
                .collect(),
            n,
            m,
        )
        .unwrap();
        let y: Vec<f64> = (0..n).map(|i| (i as f64).sin()).collect();

        let low_lambda = ridge_regression_fit(&x, &y, 0.001, true);
        let high_lambda = ridge_regression_fit(&x, &y, 100.0, true);

        let norm_low: f64 = low_lambda
            .coefficients
            .iter()
            .map(|c| c.powi(2))
            .sum::<f64>()
            .sqrt();
        let norm_high: f64 = high_lambda
            .coefficients
            .iter()
            .map(|c| c.powi(2))
            .sum::<f64>()
            .sqrt();

        assert!(
            norm_high <= norm_low + 1e-6,
            "Higher lambda should shrink coefficients: {} vs {}",
            norm_high,
            norm_low
        );
    }

    #[cfg(feature = "linalg")]
    #[test]
    fn test_ridge_regression_fit_residuals() {
        let n = 20;
        let m = 3;

        let x = FdMatrix::from_column_major(
            (0..n * m).map(|i| i as f64 / (n * m) as f64).collect(),
            n,
            m,
        )
        .unwrap();
        let y: Vec<f64> = (0..n).map(|i| i as f64 / n as f64).collect();

        let result = ridge_regression_fit(&x, &y, 0.1, true);

        for i in 0..n {
            let expected_resid = y[i] - result.fitted_values[i];
            assert!(
                (result.residuals[i] - expected_resid).abs() < 1e-10,
                "Residual mismatch at {}",
                i
            );
        }
    }

    #[cfg(feature = "linalg")]
    #[test]
    fn test_ridge_regression_fit_no_intercept() {
        let n = 30;
        let m = 5;

        let x = FdMatrix::from_column_major(
            (0..n * m).map(|i| i as f64 / (n * m) as f64).collect(),
            n,
            m,
        )
        .unwrap();
        let y: Vec<f64> = (0..n).map(|i| i as f64 / n as f64).collect();

        let result = ridge_regression_fit(&x, &y, 0.1, false);

        assert!(result.error.is_none());
        assert!(
            result.intercept.abs() < 1e-10,
            "Intercept should be 0, got {}",
            result.intercept
        );
    }

    #[cfg(feature = "linalg")]
    #[test]
    fn test_ridge_regression_fit_invalid_input() {
        let empty = FdMatrix::zeros(0, 5);
        let result = ridge_regression_fit(&empty, &[], 0.1, true);
        assert!(result.error.is_some());

        let x = FdMatrix::zeros(10, 10);
        let y = vec![0.0; 5];
        let result = ridge_regression_fit(&x, &y, 0.1, true);
        assert!(result.error.is_some());
    }

    #[test]
    fn test_all_zero_fpca() {
        // All-zero data: centering leaves zeros, SVD should return trivial result
        let n = 5;
        let m = 20;
        let data = FdMatrix::zeros(n, m);
        let t: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
        let result = fdata_to_pc(&data, 2, &t);
        // Should not panic; may return Ok with zero singular values
        if let Ok(res) = result {
            assert_eq!(res.scores.nrows(), n);
            for &sv in &res.singular_values {
                assert!(
                    sv.abs() < 1e-10,
                    "All-zero data should have zero singular values"
                );
            }
        }
    }

    #[test]
    fn test_n1_pca() {
        // Single observation: centering leaves all zeros, SVD may return trivial result
        let data = FdMatrix::from_column_major(vec![1.0, 2.0, 3.0], 1, 3).unwrap();
        let t = vec![0.0, 0.5, 1.0];
        let result = fdata_to_pc(&data, 1, &t);
        // With n=1, centering leaves all zeros, so SVD may fail or return trivial result
        // Just ensure no panic
        let _ = result;
    }

    #[test]
    fn test_constant_y_pls() {
        let n = 10;
        let m = 20;
        let data_vec: Vec<f64> = (0..n * m).map(|i| (i as f64 * 0.1).sin()).collect();
        let data = FdMatrix::from_column_major(data_vec, n, m).unwrap();
        let t: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
        let y = vec![5.0; n]; // Constant response
        let result = fdata_to_pls(&data, &y, 2, &t);
        // Constant y → centering makes y all zeros, PLS may fail
        // Just ensure no panic
        let _ = result;
    }

    // ============== FpcaResult::project tests ==============

    #[test]
    fn test_fpca_project_shape() {
        let n = 20;
        let m = 30;
        let ncomp = 3;
        let (data, t) = generate_test_fdata(n, m);
        let fpca = fdata_to_pc(&data, ncomp, &t).unwrap();

        let new_data = FdMatrix::zeros(5, m);
        let scores = fpca.project(&new_data).unwrap();
        assert_eq!(scores.shape(), (5, ncomp));
    }

    #[test]
    fn test_fpca_project_reproduces_training_scores() {
        let n = 20;
        let m = 30;
        let ncomp = 3;
        let (data, t) = generate_test_fdata(n, m);
        let fpca = fdata_to_pc(&data, ncomp, &t).unwrap();

        // Projecting the training data should reproduce the original scores
        let scores = fpca.project(&data).unwrap();
        for i in 0..n {
            for k in 0..ncomp {
                assert!(
                    (scores[(i, k)] - fpca.scores[(i, k)]).abs() < 1e-8,
                    "Score mismatch at ({}, {}): {} vs {}",
                    i,
                    k,
                    scores[(i, k)],
                    fpca.scores[(i, k)]
                );
            }
        }
    }

    #[test]
    fn test_fpca_project_dimension_mismatch() {
        let (data, t) = generate_test_fdata(20, 30);
        let fpca = fdata_to_pc(&data, 3, &t).unwrap();

        let wrong_m = FdMatrix::zeros(5, 20); // wrong number of columns
        assert!(fpca.project(&wrong_m).is_err());
    }

    // ============== FpcaResult::reconstruct tests ==============

    #[test]
    fn test_fpca_reconstruct_shape() {
        let n = 10;
        let m = 30;
        let ncomp = 5;
        let (data, t) = generate_test_fdata(n, m);
        let fpca = fdata_to_pc(&data, ncomp, &t).unwrap();

        let recon = fpca.reconstruct(&fpca.scores, 3).unwrap();
        assert_eq!(recon.shape(), (n, m));
    }

    #[test]
    fn test_fpca_reconstruct_full_matches_original() {
        let n = 10;
        let m = 30;
        let ncomp = n.min(m);
        let (data, t) = generate_test_fdata(n, m);
        let fpca = fdata_to_pc(&data, ncomp, &t).unwrap();

        // Full reconstruction should recover original data
        let recon = fpca.reconstruct(&fpca.scores, ncomp).unwrap();
        for i in 0..n {
            for j in 0..m {
                assert!(
                    (recon[(i, j)] - data[(i, j)]).abs() < 0.1,
                    "Reconstruction error at ({}, {}): {} vs {}",
                    i,
                    j,
                    recon[(i, j)],
                    data[(i, j)]
                );
            }
        }
    }

    #[test]
    fn test_fpca_reconstruct_fewer_components() {
        let n = 20;
        let m = 30;
        let ncomp = 5;
        let (data, t) = generate_test_fdata(n, m);
        let fpca = fdata_to_pc(&data, ncomp, &t).unwrap();

        let recon2 = fpca.reconstruct(&fpca.scores, 2).unwrap();
        let recon5 = fpca.reconstruct(&fpca.scores, 5).unwrap();
        assert_eq!(recon2.shape(), (n, m));
        assert_eq!(recon5.shape(), (n, m));
    }

    #[test]
    fn test_fpca_reconstruct_invalid_ncomp() {
        let (data, t) = generate_test_fdata(10, 30);
        let fpca = fdata_to_pc(&data, 3, &t).unwrap();

        // Zero components
        assert!(fpca.reconstruct(&fpca.scores, 0).is_err());
        // More components than available
        assert!(fpca.reconstruct(&fpca.scores, 10).is_err());
    }

    // ============== PlsResult::project tests ==============

    #[test]
    fn test_pls_project_shape() {
        let n = 20;
        let m = 30;
        let ncomp = 3;
        let (x, t) = generate_test_fdata(n, m);
        let y: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let pls = fdata_to_pls(&x, &y, ncomp, &t).unwrap();

        let new_x = FdMatrix::zeros(5, m);
        let scores = pls.project(&new_x).unwrap();
        assert_eq!(scores.shape(), (5, ncomp));
    }

    #[test]
    fn test_pls_project_reproduces_training_scores() {
        let n = 20;
        let m = 30;
        let ncomp = 3;
        let (x, t) = generate_test_fdata(n, m);
        let y: Vec<f64> = (0..n).map(|i| (i as f64 / n as f64) + 0.1).collect();
        let pls = fdata_to_pls(&x, &y, ncomp, &t).unwrap();

        // Projecting the training data should reproduce the original scores
        let scores = pls.project(&x).unwrap();
        for i in 0..n {
            for k in 0..ncomp {
                assert!(
                    (scores[(i, k)] - pls.scores[(i, k)]).abs() < 1e-8,
                    "Score mismatch at ({}, {}): {} vs {}",
                    i,
                    k,
                    scores[(i, k)],
                    pls.scores[(i, k)]
                );
            }
        }
    }

    #[test]
    fn test_pls_project_dimension_mismatch() {
        let (x, t) = generate_test_fdata(20, 30);
        let y: Vec<f64> = (0..20).map(|i| i as f64).collect();
        let pls = fdata_to_pls(&x, &y, 3, &t).unwrap();

        let wrong_m = FdMatrix::zeros(5, 20); // wrong number of columns
        assert!(pls.project(&wrong_m).is_err());
    }

    #[test]
    fn test_pls_x_means_stored() {
        let n = 20;
        let m = 30;
        let (x, t) = generate_test_fdata(n, m);
        let y: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let pls = fdata_to_pls(&x, &y, 3, &t).unwrap();

        // x_means should be stored and have correct length
        assert_eq!(pls.x_means.len(), m);
    }

    // ============== Regression tests for issue #22 ==============

    /// Regression test: projection of original data recovers original scores.
    #[test]
    fn fpca_project_recovers_original_scores() {
        let n = 15;
        let m = 40;
        let argvals: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
        let vals: Vec<f64> = (0..n)
            .flat_map(|i| {
                argvals
                    .iter()
                    .map(move |&t| (2.0 * PI * t).sin() + 0.3 * i as f64 * t)
            })
            .collect();
        let data = FdMatrix::from_column_major(vals, n, m).unwrap();
        let fpca = fdata_to_pc(&data, 3, &argvals).unwrap();

        // project the training data — should match original scores
        let projected = fpca.project(&data).unwrap();
        for i in 0..n {
            for k in 0..3 {
                let diff = (fpca.scores[(i, k)] - projected[(i, k)]).abs();
                assert!(
                    diff < 1e-8,
                    "project score [{i},{k}] mismatch: orig={:.6}, proj={:.6}",
                    fpca.scores[(i, k)],
                    projected[(i, k)]
                );
            }
        }
    }

    /// Regression test: weights are stored and have correct properties.
    #[test]
    fn fpca_weights_are_stored() {
        let m = 50;
        let argvals: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
        let data =
            FdMatrix::from_column_major((0..150).map(|i| (i as f64 * 0.1).sin()).collect(), 3, m)
                .unwrap();
        let fpca = fdata_to_pc(&data, 2, &argvals).unwrap();

        // Weights should exist and be positive
        assert_eq!(fpca.weights.len(), m);
        assert!(fpca.weights.iter().all(|&w| w > 0.0));

        // Weights should sum to approximately the domain length (1.0 for [0,1])
        let sum: f64 = fpca.weights.iter().sum();
        assert!(
            (sum - 1.0).abs() < 0.01,
            "weight sum should ≈ 1.0, got {sum}"
        );
    }

    /// Regression test: variance explained is consistent across grid densities.
    #[test]
    fn fpca_variance_explained_grid_invariant() {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        let n = 20;
        let mut rng = StdRng::seed_from_u64(99);
        let coeffs: Vec<(f64, f64)> = (0..n)
            .map(|_| (rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0)))
            .collect();

        let make_data = |m: usize| -> (FdMatrix, Vec<f64>) {
            let t: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
            let mut vals = vec![0.0; n * m];
            for (i, &(a, b)) in coeffs.iter().enumerate() {
                for (j, &tj) in t.iter().enumerate() {
                    vals[i + j * n] = a * (2.0 * PI * tj).sin() + b * (4.0 * PI * tj).cos();
                }
            }
            (FdMatrix::from_column_major(vals, n, m).unwrap(), t)
        };

        let (d1, t1) = make_data(41);
        let (d2, t2) = make_data(201);
        let f1 = fdata_to_pc(&d1, 2, &t1).unwrap();
        let f2 = fdata_to_pc(&d2, 2, &t2).unwrap();

        let total1: f64 = f1.singular_values.iter().map(|s| s * s).sum();
        let total2: f64 = f2.singular_values.iter().map(|s| s * s).sum();
        let pve1 = f1.singular_values[0].powi(2) / total1;
        let pve2 = f2.singular_values[0].powi(2) / total2;

        assert!(
            (pve1 - pve2).abs() < 0.05,
            "variance explained differs: coarse={pve1:.4}, fine={pve2:.4}"
        );
    }

    #[test]
    fn fpca_scores_invariant_to_grid_density() {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        let n = 20;

        // Generate random coefficients once
        let mut rng = StdRng::seed_from_u64(42);
        let coeffs: Vec<(f64, f64)> = (0..n)
            .map(|_| (rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0)))
            .collect();

        // Helper: generate data on a given grid from the same analytic expression
        let make_data = |m: usize| -> (FdMatrix, Vec<f64>) {
            let t: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
            let mut vals = vec![0.0; n * m];
            for (i, &(a, b)) in coeffs.iter().enumerate() {
                for (j, &tj) in t.iter().enumerate() {
                    vals[i + j * n] = a * (2.0 * PI * tj).sin() + b * (4.0 * PI * tj).cos();
                }
            }
            let data = FdMatrix::from_column_major(vals, n, m).unwrap();
            (data, t)
        };

        let (data1, t1) = make_data(51);
        let (data2, t2) = make_data(201);

        let fpca1 = fdata_to_pc(&data1, 2, &t1).unwrap();
        let fpca2 = fdata_to_pc(&data2, 2, &t2).unwrap();

        // Scores should be approximately the same (allow sign flip per component)
        for k in 0..2 {
            // Determine sign: use the sign of the dot product between score vectors
            let dot: f64 = (0..n)
                .map(|i| fpca1.scores[(i, k)] * fpca2.scores[(i, k)])
                .sum();
            let sign = if dot >= 0.0 { 1.0 } else { -1.0 };

            for i in 0..n {
                let s1 = fpca1.scores[(i, k)];
                let s2 = sign * fpca2.scores[(i, k)];
                let rel_diff = if s1.abs() > 1e-6 {
                    (s1 - s2).abs() / s1.abs()
                } else {
                    (s1 - s2).abs()
                };
                assert!(
                    rel_diff < 0.10,
                    "score [{i},{k}] differs: coarse={s1:.4}, fine={s2:.4}, rel_diff={rel_diff:.4}"
                );
            }
        }
    }

    // --------------------------------------------------------------------
    // DIF-03: differentiable FPCA score projection.
    // --------------------------------------------------------------------

    /// Build n spanning full-rank curves (random combos of three basis
    /// functions with distinct per-curve coefficients — NOT phase-shifted
    /// copies of one sinusoid, which would be rank-deficient).
    fn spanning_fpca(n: usize, m: usize, ncomp: usize, seed: u64) -> (FpcaResult, Vec<f64>) {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};
        let mut rng = StdRng::seed_from_u64(seed);
        let argvals: Vec<f64> = (0..m).map(|j| j as f64 / (m - 1) as f64).collect();
        let mut data = FdMatrix::zeros(n, m);
        for i in 0..n {
            let a: f64 = rng.gen_range(-1.0..1.0);
            let b: f64 = rng.gen_range(-1.0..1.0);
            let c: f64 = rng.gen_range(-0.5..0.5);
            for (j, &t) in argvals.iter().enumerate() {
                data[(i, j)] =
                    a * (PI * t).sin() + b * (2.0 * PI * t).cos() + c * (3.0 * PI * t).sin();
            }
        }
        let fpca = fdata_to_pc(&data, ncomp, &argvals).unwrap();
        (fpca, argvals)
    }

    #[test]
    fn fpca_score_gradient_dual() {
        // SC #5 analytic: Dual gradient of score_k w.r.t. curve[j] must equal
        // the closed form rotation[(j,k)] * weights[j] to <=1e-12.
        use crate::autodiff::Dual;
        let (fpca, argvals) = spanning_fpca(15, 40, 3, 7);
        let m = argvals.len();
        let ncomp = fpca.rotation.ncols();
        // A fresh test curve not in the training set.
        let curve: Vec<f64> = argvals
            .iter()
            .map(|&t| 0.7 * (3.0 * PI * t).sin() + 0.4 * (PI * t).cos())
            .collect();
        for j in 0..m {
            let curve_dual: Vec<Dual> = curve
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    if i == j {
                        Dual::seed(v)
                    } else {
                        Dual::constant(v)
                    }
                })
                .collect();
            let scores = fpca.project_generic(&curve_dual);
            for k in 0..ncomp {
                let grad = scores[k].tangent;
                let closed = fpca.rotation[(j, k)] * fpca.weights[j];
                assert!(
                    (grad - closed).abs() <= 1e-12,
                    "j={j} k={k}: dual grad {grad} vs closed {closed}"
                );
            }
        }
    }

    #[test]
    fn fpca_score_generic_f64_parity() {
        // SC #6: project_scores_generic::<f64> == FpcaResult::project (<=1e-12).
        let (fpca, argvals) = spanning_fpca(15, 40, 3, 11);
        let m = argvals.len();
        let ncomp = fpca.rotation.ncols();
        let curve: Vec<f64> = argvals
            .iter()
            .map(|&t| 0.5 * (2.0 * PI * t).cos() + 0.3 * (PI * t).sin())
            .collect();
        let generic = fpca.project_generic(&curve);
        let one_row = FdMatrix::from_column_major(curve.clone(), 1, m).unwrap();
        let via_project = fpca.project(&one_row).unwrap();
        for k in 0..ncomp {
            assert!(
                (generic[k] - via_project[(0, k)]).abs() <= 1e-12,
                "k={k}: generic {} vs project {}",
                generic[k],
                via_project[(0, k)]
            );
        }
    }

    #[test]
    fn fpca_score_gradient_vs_fd() {
        // SC #5 FD: Dual gradient vs central finite differences (<=1e-6).
        use crate::autodiff::Dual;
        let (fpca, argvals) = spanning_fpca(15, 40, 3, 7);
        let m = argvals.len();
        let ncomp = fpca.rotation.ncols();
        let curve: Vec<f64> = argvals
            .iter()
            .map(|&t| 0.7 * (3.0 * PI * t).sin() + 0.4 * (PI * t).cos())
            .collect();
        let h = 1e-8;
        for j in 0..m {
            let curve_dual: Vec<Dual> = curve
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    if i == j {
                        Dual::seed(v)
                    } else {
                        Dual::constant(v)
                    }
                })
                .collect();
            let dual = fpca.project_generic(&curve_dual);
            let mut cp = curve.clone();
            let mut cm = curve.clone();
            cp[j] += h;
            cm[j] -= h;
            let fp = fpca.project_generic::<f64>(&cp);
            let fm = fpca.project_generic::<f64>(&cm);
            for k in 0..ncomp {
                let fd = (fp[k] - fm[k]) / (2.0 * h);
                assert!(
                    (dual[k].tangent - fd).abs() <= 1e-6,
                    "j={j} k={k}: dual {} vs fd {fd}",
                    dual[k].tangent
                );
            }
        }
    }

    #[test]
    fn norm_of_the_curves_by_hand() {
        let x = FdMatrix::from_column_major(vec![3.0, 4.0, 0.0, 5.0], 2, 2).unwrap();
        // 1 (9 + 16) + 2 (0 + 25)
        assert!((pls_curves_norm(&x, &[1.0, 2.0]) - 75.0f64.sqrt()).abs() < 1e-14);
    }

    /// Without a penalty and with a linear response, the fitted values are the response.
    #[cfg(feature = "linalg")]
    #[test]
    fn ridge_fitted_values_of_a_linear_response() {
        let x = FdMatrix::from_column_major(vec![0.0, 1.0, 2.0, 5.0, 1.0, 0.0, 3.0, 1.0], 4, 2);
        let x = x.unwrap();
        let y: Vec<f64> = (0..4)
            .map(|i| 7.0 + 3.0 * x[(i, 0)] - 0.5 * x[(i, 1)])
            .collect();
        let fit = try_ridge_regression_fit(&x, &y, 0.0, true).unwrap();
        for (a, b) in fit.fitted_values.iter().zip(&y) {
            assert!((a - b).abs() < 1e-9, "{a} {b}");
        }
        assert!((fit.r_squared - 1.0).abs() < 1e-12);
    }

    /// Very small units of the curves or of y do not end the iteration early.
    #[test]
    fn pls_components_do_not_depend_on_the_units() {
        let (n, m) = (12, 9);
        let t: Vec<f64> = (0..m).map(|j| j as f64 / 8.0).collect();
        let values = crate::test_helpers::lcg_values(n * m + n, 5);
        let x = |unit: f64| {
            let v = values[..n * m].iter().map(|v| v * unit).collect();
            FdMatrix::from_column_major(v, n, m).unwrap()
        };
        let y = |unit: f64| -> Vec<f64> { values[n * m..].iter().map(|v| v * unit).collect() };
        let fit = fdata_to_pls(&x(1.0), &y(1.0), 3, &t).unwrap();
        for (ux, uy) in [(1.0, 1e-20), (1e-20, 1.0), (1e-30, 1e30)] {
            let other = fdata_to_pls(&x(ux), &y(uy), 3, &t).unwrap();
            assert_eq!(other.n_used(), 3);
            for (a, b) in other.scores.as_slice().iter().zip(fit.scores.as_slice()) {
                assert!((a / ux - b).abs() < 1e-9, "{ux} {uy}: {a} {b}");
            }
        }
    }
}
