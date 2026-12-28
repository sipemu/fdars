//! Multivariate Functional Principal Component Analysis (MFPCA).
//!
//! Extends univariate FPCA to handle multiple functional variables
//! observed on potentially different grids. Variables are optionally
//! weighted by their inverse standard deviation before joint SVD.
//!
//! # Algorithm
//!
//! 1. Center each variable by its column means.
//! 2. Standardize each variable by its scale (sqrt of mean column variance)
//!    when `weighted = true`. This ensures variables on different scales
//!    contribute equally to the joint decomposition.
//! 3. Horizontally concatenate the centered/scaled variables into an
//!    n × (sum m_p) matrix and perform truncated SVD.
//! 4. Extract scores as U * S and eigenfunctions from V. Eigenfunctions
//!    are back-scaled by the per-variable scale factor when reconstructing,
//!    so that reconstruction returns values on the original measurement scale.
//!
//! # Grids
//!
//! [`mfpca`] sums over the grid points. Its components therefore depend on where the points are and
//! how many each variable has: a dense part of a grid, or a variable with more points, gets more weight.
//! [`mfpca_with_argvals`] takes the grids and replaces the sums by integrals.
//!
//! # Projection accuracy
//!
//! The projection error ||X - X_hat||² is bounded by sum_{l > ncomp} lambda_l
//! (the sum of discarded eigenvalues). This provides an a priori error bound
//! for choosing ncomp: retain enough components so that the discarded
//! eigenvalue tail is acceptably small relative to the total variance.
//!
//! # Scale threshold
//!
//! Variables with scale < 1e-12 (relative to the maximum scale across all
//! variables) are treated as constant and receive unit weight (scale = 1.0).
//! This prevents numerical issues from near-zero denominators in the
//! standardization step.
//!
//! # References
//!
//! - Happ, C. & Greven, S. (2018). Multivariate functional principal component
//!   analysis for data observed on different (dimensional) domains. *Journal of
//!   the American Statistical Association*, 113(522), 649-659. The weighting
//!   scheme follows Section 2.2 (standardization by variable-specific scale)
//!   and the eigendecomposition is described in Section 2.3, Eq. 3-5.

use crate::error::FdarError;
use crate::grid::{
    check_not_decreasing, fpca_weights, relative_cell_widths, scale_columns, validate_points,
};
use crate::linalg::svd_checked;
use crate::matrix::FdMatrix;

/// Configuration for multivariate FPCA.
///
/// Construct via `MfpcaConfig::default()`, then assign the fields you need (e.g. `let mut c = MfpcaConfig::default(); c.field = …;`). This struct is `#[non_exhaustive]`, so external crates cannot build it with a struct literal — not even functional-update `..Default::default()` form.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MfpcaConfig {
    /// Number of principal components to extract (default 5).
    pub ncomp: usize,
    /// Whether to weight each variable by 1/std_dev before SVD (default true).
    pub weighted: bool,
}

impl Default for MfpcaConfig {
    fn default() -> Self {
        Self {
            ncomp: 5,
            weighted: true,
        }
    }
}

/// Result of multivariate FPCA.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct MfpcaResult {
    /// Score matrix (n x ncomp).
    pub scores: FdMatrix,
    /// Eigenfunctions split by variable (one FdMatrix per variable, each m_p x ncomp).
    /// [`reconstruct`](Self::reconstruct) uses them.
    pub eigenfunctions: Vec<FdMatrix>,
    /// Eigenvalues (length ncomp): squared singular values divided by (n-1).
    pub eigenvalues: Vec<f64>,
    /// Per-variable mean functions.
    pub means: Vec<Vec<f64>>,
    /// Per-variable standard deviations (sqrt of mean column variance; with grids, of the mean variance over
    /// the domain).
    pub scales: Vec<f64>,
    /// Grid sizes per variable.
    pub grid_sizes: Vec<usize>,
    /// Combined rotation matrix (sum(m_p) x ncomp) for projection: the eigenfunctions times the integration
    /// weights, which are 1 in [`mfpca`].
    pub(super) combined_rotation: FdMatrix,
    /// Threshold below which a variable's scale is treated as 1.0 (avoids division by near-zero).
    pub(super) scale_threshold: f64,
}

impl MfpcaResult {
    /// Project new multivariate functional data onto the MFPCA score space.
    ///
    /// Each element of `new_data` is an n_new x m_p matrix for variable p, on the training grid of the
    /// variable. Only the number of points is checked. Move curves on another grid to it with
    /// [`curves_on_fit_grid`](crate::fit_grid::curves_on_fit_grid).
    ///
    /// # Errors
    ///
    /// Returns [`FdarError::InvalidDimension`] if the number of variables or
    /// their grid sizes do not match the training data.
    pub fn project(&self, new_data: &[&FdMatrix]) -> Result<FdMatrix, FdarError> {
        self.validate_project(new_data)?;

        let n_new = new_data[0].nrows();
        let ncomp = self.scores.ncols();
        let total_cols: usize = self.grid_sizes.iter().sum();

        // Center, scale, and stack
        let mut stacked = FdMatrix::zeros(n_new, total_cols);
        let mut col_offset = 0;
        for (p, &var) in new_data.iter().enumerate() {
            let m_p = self.grid_sizes[p];
            let scale = if self.scales[p] >= self.scale_threshold {
                self.scales[p]
            } else {
                1.0
            };
            for i in 0..n_new {
                for j in 0..m_p {
                    let centered = var[(i, j)] - self.means[p][j];
                    stacked[(i, col_offset + j)] = centered / scale;
                }
            }
            col_offset += m_p;
        }

        // Multiply by combined rotation: scores = stacked * rotation
        let mut scores = FdMatrix::zeros(n_new, ncomp);
        for i in 0..n_new {
            for k in 0..ncomp {
                let mut sum = 0.0;
                for j in 0..total_cols {
                    sum += stacked[(i, j)] * self.combined_rotation[(j, k)];
                }
                scores[(i, k)] = sum;
            }
        }
        Ok(scores)
    }

    /// Shape validation for [`MfpcaResult::project`] (variable count, total
    /// columns, then per-variable columns/rows in variable order).
    fn validate_project(&self, new_data: &[&FdMatrix]) -> Result<(), FdarError> {
        if new_data.len() != self.means.len() {
            return Err(FdarError::InvalidDimension {
                parameter: "new_data",
                expected: format!("{} variables", self.means.len()),
                actual: format!("{} variables", new_data.len()),
            });
        }

        // Early check: total columns across all variables must match the
        // combined rotation matrix rows (i.e., the sum of training grid sizes).
        let total_input_cols: usize = new_data.iter().map(|v| v.ncols()).sum();
        let expected_total: usize = self.grid_sizes.iter().sum();
        if total_input_cols != expected_total {
            return Err(FdarError::InvalidDimension {
                parameter: "new_data",
                expected: format!("{expected_total} total columns across all variables"),
                actual: format!("{total_input_cols} total columns"),
            });
        }

        let n_new = new_data[0].nrows();
        for (p, &var) in new_data.iter().enumerate() {
            let m_p = self.grid_sizes[p];
            if var.ncols() != m_p {
                return Err(FdarError::InvalidDimension {
                    parameter: "new_data",
                    expected: format!("{m_p} columns for variable {p}"),
                    actual: format!("{} columns", var.ncols()),
                });
            }
            if var.nrows() != n_new {
                return Err(FdarError::InvalidDimension {
                    parameter: "new_data",
                    expected: format!("{n_new} rows for all variables"),
                    actual: format!("{} rows for variable {p}", var.nrows()),
                });
            }
        }
        Ok(())
    }

    /// Reconstruct multivariate functional data from scores.
    ///
    /// Returns one FdMatrix per variable (n x m_p).
    ///
    /// # Errors
    ///
    /// Returns [`FdarError::InvalidParameter`] if `ncomp` exceeds available components, and
    /// [`FdarError::InvalidDimension`] if `eigenfunctions` was changed and no longer has the shape of the fit.
    pub fn reconstruct(&self, scores: &FdMatrix, ncomp: usize) -> Result<Vec<FdMatrix>, FdarError> {
        let max_comp = self.combined_rotation.ncols().min(scores.ncols());
        if ncomp == 0 || ncomp > max_comp {
            return Err(FdarError::InvalidParameter {
                parameter: "ncomp",
                message: format!("ncomp={ncomp} must be in 1..={max_comp}"),
            });
        }

        self.validate_eigenfunctions(ncomp)?;

        let n = scores.nrows();
        // Per variable: scores * eigenfunctions^T, un-scaled, plus the mean
        let mut result = Vec::with_capacity(self.means.len());
        for (p, m_p) in self.grid_sizes.iter().enumerate() {
            let eigenfunctions = &self.eigenfunctions[p];
            let scale = if self.scales[p] >= self.scale_threshold {
                self.scales[p]
            } else {
                1.0
            };
            let mut var_mat = FdMatrix::zeros(n, *m_p);
            for i in 0..n {
                for j in 0..*m_p {
                    let mut val = 0.0;
                    for k in 0..ncomp {
                        val += scores[(i, k)] * eigenfunctions[(j, k)];
                    }
                    var_mat[(i, j)] = val * scale + self.means[p][j];
                }
            }
            result.push(var_mat);
        }
        Ok(result)
    }

    /// Require the public field `eigenfunctions` to have one block per variable with `ncomp` components.
    fn validate_eigenfunctions(&self, ncomp: usize) -> Result<(), FdarError> {
        let blocks = &self.eigenfunctions;
        let fits = blocks.len() == self.grid_sizes.len()
            && blocks
                .iter()
                .zip(&self.grid_sizes)
                .all(|(b, &m_p)| b.nrows() == m_p && b.ncols() >= ncomp);
        if fits {
            return Ok(());
        }
        let shapes: Vec<_> = blocks.iter().map(FdMatrix::shape).collect();
        Err(FdarError::InvalidDimension {
            parameter: "eigenfunctions",
            expected: format!("{:?} rows, at least {ncomp} columns", self.grid_sizes),
            actual: format!("{shapes:?}"),
        })
    }
}

/// Perform multivariate FPCA on multiple functional variables.
///
/// The components depend on the spacing and the number of the grid points, because all points of all
/// variables count the same. Use [`mfpca_with_argvals`] if a grid is uneven or the variables have different
/// numbers of points.
///
/// # Arguments
/// * `variables` - Slice of n x m_p matrices, one per functional variable
/// * `config` - MFPCA configuration
///
/// # Example
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::spm::mfpca::{mfpca, MfpcaConfig};
/// let var1 = FdMatrix::from_column_major(vec![1.0,2.0,3.0,4.0,5.0,6.0], 3, 2).unwrap();
/// let var2 = FdMatrix::from_column_major(vec![0.5,1.5,2.5,3.5,4.5,5.5], 3, 2).unwrap();
/// let mut config = MfpcaConfig::default();
/// config.ncomp = 2;
/// config.weighted = true;
/// let result = mfpca(&[&var1, &var2], &config).unwrap();
/// assert_eq!(result.eigenvalues.len(), 2);
/// assert!(result.eigenvalues[0] >= result.eigenvalues[1]);
/// ```
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if no variables are provided or
/// variables have inconsistent row counts. Returns [`FdarError::ComputationFailed`]
/// if the SVD fails.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn mfpca(variables: &[&FdMatrix], config: &MfpcaConfig) -> Result<MfpcaResult, FdarError> {
    mfpca_weighted(variables, None, config)
}

/// [`mfpca`] for curves observed on the grids `argvals_list`, one per variable.
///
/// Sums over the grid points become integrals over the domains, so the components do not depend on how
/// the grids are spaced or how many points they have, up to the error of the integration rule. The inner
/// product of the (scaled) curves f and g is
///
/// - `weighted = true`: `Σ_p 1/|T_p| ∫ f_p g_p dt`, the mean over the domain `T_p` of each variable, after
///   division by [`scales`](MfpcaResult::scales). Every variable then has a total variance of 1. This is the
///   weight `1 / ∫ Var(X_p) dt` of Happ & Greven (2018). The units of the grids do not matter.
/// - `weighted = false`: `Σ_p ∫ f_p g_p dt`. Variables with a longer domain count more.
///
/// The eigenfunctions have norm 1 in this inner product. So scores, eigenvalues and eigenfunctions have
/// another scale than those of [`mfpca`], also on uniform grids; T² does not. As there, the sign of
/// a component is arbitrary. [`MfpcaResult::project`] and [`MfpcaResult::reconstruct`] use the same inner
/// product.
///
/// # Arguments
/// * `variables` - Slice of n x m_p matrices, one per functional variable
/// * `argvals_list` - Evaluation points of each variable (length m_p)
/// * `config` - MFPCA configuration
///
/// # Errors
///
/// As [`mfpca`]; also [`FdarError::InvalidDimension`] if there is not one grid per variable and one point
/// per column, and [`FdarError::InvalidParameter`] if a grid is not finite and strictly increasing.
///
/// # Example
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::spm::mfpca::{mfpca_with_argvals, MfpcaConfig};
///
/// // Lines with a random slope, on an uneven grid: X(t) = u t, so ψ(t) = √3 t on [0, 1].
/// let t = [0.0, 0.05, 0.1, 0.15, 0.2, 0.4, 0.6, 0.8, 1.0];
/// let mut x = FdMatrix::zeros(4, 9);
/// for (i, u) in [-3.0, -1.0, 1.0, 3.0].iter().enumerate() {
///     for (j, t) in t.iter().enumerate() {
///         x[(i, j)] = u * t;
///     }
/// }
/// let mut config = MfpcaConfig::default();
/// config.ncomp = 1;
/// config.weighted = false;
/// let fit = mfpca_with_argvals(&[&x], &[&t], &config).unwrap();
/// // Var(u) = 20/3 and ∫ t² dt = 1/3.
/// assert!((fit.eigenvalues[0] - 20.0 / 9.0).abs() < 1e-10);
/// assert!((fit.eigenfunctions[0][(8, 0)].abs() - 3f64.sqrt()).abs() < 1e-10);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn mfpca_with_argvals(
    variables: &[&FdMatrix],
    argvals_list: &[&[f64]],
    config: &MfpcaConfig,
) -> Result<MfpcaResult, FdarError> {
    if argvals_list.len() != variables.len() {
        return Err(FdarError::InvalidDimension {
            parameter: "argvals_list",
            expected: format!("{} (one grid per variable)", variables.len()),
            actual: argvals_list.len().to_string(),
        });
    }
    let mut weights = Vec::with_capacity(variables.len());
    for (var, argvals) in variables.iter().zip(argvals_list) {
        validate_points(argvals, var.ncols(), "argvals_list")?;
        let mut w = fpca_weights(argvals);
        if config.weighted {
            let length: f64 = w.iter().sum();
            w.iter_mut().for_each(|w| *w /= length);
        }
        weights.push(w);
    }
    mfpca_weighted(variables, Some(&weights), config)
}

/// Weights that make [`mfpca`] independent of the grids but keep its scale, or `None` if all points already
/// count the same: evenly spaced grids with the same number of points.
///
/// A point counts by the width of its cell, and every variable counts like one with the mean number of
/// points.
pub(super) fn grid_weights(argvals_list: &[&[f64]]) -> Result<Option<Vec<Vec<f64>>>, FdarError> {
    let widths: Vec<Option<Vec<f64>>> = argvals_list
        .iter()
        .map(|t| relative_cell_widths(t))
        .collect();
    let same_size = argvals_list.windows(2).all(|w| w[0].len() == w[1].len());
    if same_size && widths.iter().all(Option::is_none) {
        return Ok(None);
    }
    let total: usize = argvals_list.iter().map(|t| t.len()).sum();
    let mean_size = total as f64 / argvals_list.len() as f64;
    let mut weights = Vec::with_capacity(argvals_list.len());
    for (width, argvals) in widths.into_iter().zip(argvals_list) {
        let mut w = width.unwrap_or_else(|| vec![1.0; argvals.len()]);
        if let Some(j) = w.iter().position(|w| !(w.is_finite() && *w > 0.0)) {
            check_not_decreasing(argvals, "argvals_list")?;
            return Err(FdarError::InvalidParameter {
                parameter: "argvals_list",
                message: format!(
                    "the point {} at index {j} has no part of the domain; a point may occur twice inside a grid, \
                     but not at its start or end, and not more often",
                    argvals[j]
                ),
            });
        }
        let factor = mean_size / w.iter().sum::<f64>();
        w.iter_mut().for_each(|w| *w *= factor);
        weights.push(w);
    }
    Ok(Some(weights))
}

/// MFPCA with one positive weight per grid point of each variable; `None` counts every point as 1.
pub(super) fn mfpca_weighted(
    variables: &[&FdMatrix],
    weights: Option<&[Vec<f64>]>,
    config: &MfpcaConfig,
) -> Result<MfpcaResult, FdarError> {
    let n = mfpca_validate(variables)?;

    let grid_sizes: Vec<usize> = variables.iter().map(|v| v.ncols()).collect();
    let total_cols: usize = grid_sizes.iter().sum();
    let ncomp = config.ncomp.min(n).min(total_cols);

    // Step 1: Center each variable and compute scale
    let (means, mut scales) = mfpca_compute_means_scales(variables, weights, n);

    // Use relative threshold for scale: 1e-12 * max(scales).
    // Variables with scale below this threshold contribute negligible variance
    // and are effectively constant. Treating them as unscaled avoids division
    // by near-zero values.
    let max_scale = scales.iter().cloned().fold(0.0_f64, f64::max);
    let scale_threshold = 1e-12 * max_scale.max(1e-15); // floor to avoid 0

    // Step 2: Build stacked matrix (n x total_cols)
    // NOTE: mfpca_build_stacked takes &mut scales to propagate the scales[p]=1.0
    // mutation (when !weighted) back to the caller — preserving MfpcaResult.scales
    // for use in MfpcaResult::project() and reconstruct().
    let mut stacked = mfpca_build_stacked(
        variables,
        &means,
        &mut scales,
        &grid_sizes,
        n,
        total_cols,
        config.weighted,
        scale_threshold,
    );

    // The SVD of the curves times sqrt(w) sums with the weights w.
    let sqrt_weights: Option<Vec<f64>> =
        weights.map(|w| w.iter().flatten().map(|w| w.sqrt()).collect());
    if let Some(factors) = &sqrt_weights {
        scale_columns(&mut stacked, factors);
    }

    // Step 3: SVD on stacked matrix
    let svd = svd_checked(stacked.to_dmatrix(), true, true, "MFPCA SVD")?;

    let v_t = svd
        .v_t
        .as_ref()
        .ok_or_else(|| FdarError::ComputationFailed {
            operation: "MFPCA SVD",
            detail: "SVD failed to produce V_t matrix".to_string(),
        })?;

    let u = svd.u.as_ref().ok_or_else(|| FdarError::ComputationFailed {
        operation: "MFPCA SVD",
        detail: "SVD failed to produce U matrix".to_string(),
    })?;

    // Step 4: Extract components
    let (scores, mut combined_rotation, eigenvalues, mut eigenfunctions) =
        mfpca_extract_components(&svd, u, v_t, ncomp, n, total_cols, &grid_sizes)?;
    if let Some(factors) = &sqrt_weights {
        mfpca_apply_weights(&mut combined_rotation, &mut eigenfunctions, factors);
    }

    Ok(MfpcaResult {
        scores,
        eigenfunctions,
        eigenvalues,
        means,
        scales,
        grid_sizes,
        combined_rotation,
        scale_threshold,
    })
}

/// Validate inputs for `mfpca` and return `n` (number of observations).
fn mfpca_validate(variables: &[&FdMatrix]) -> Result<usize, FdarError> {
    if variables.is_empty() {
        return Err(FdarError::InvalidDimension {
            parameter: "variables",
            expected: "at least 1 variable".to_string(),
            actual: "0 variables".to_string(),
        });
    }

    let n = variables[0].nrows();
    if n < 2 {
        return Err(FdarError::InvalidDimension {
            parameter: "variables",
            expected: "at least 2 observations".to_string(),
            actual: format!("{n} observations"),
        });
    }

    for (p, var) in variables.iter().enumerate() {
        if var.nrows() != n {
            return Err(FdarError::InvalidDimension {
                parameter: "variables",
                expected: format!("{n} rows for all variables"),
                actual: format!("{} rows for variable {p}", var.nrows()),
            });
        }
    }

    Ok(n)
}

/// Turn the singular vectors of the curves times `sqrt(w)` into eigenfunctions (divided by `sqrt(w)`) and the
/// matrix for projection (times `sqrt(w)`).
fn mfpca_apply_weights(
    combined_rotation: &mut FdMatrix,
    eigenfunctions: &mut [FdMatrix],
    sqrt_weights: &[f64],
) {
    for k in 0..combined_rotation.ncols() {
        let mut factors = sqrt_weights.iter();
        for block in eigenfunctions.iter_mut() {
            for (v, f) in block.column_mut(k).iter_mut().zip(&mut factors) {
                *v /= f;
            }
        }
        for (v, f) in combined_rotation.column_mut(k).iter_mut().zip(sqrt_weights) {
            *v *= f;
        }
    }
}

/// Compute per-variable column means and scales (sqrt of mean column variance).
///
/// Returns `(means, scales)` where `means[p]` is the mean function for variable p
/// and `scales[p]` is the sqrt of its (weighted) mean column variance.
fn mfpca_compute_means_scales(
    variables: &[&FdMatrix],
    weights: Option<&[Vec<f64>]>,
    n: usize,
) -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut means: Vec<Vec<f64>> = Vec::with_capacity(variables.len());
    let mut scales: Vec<f64> = Vec::with_capacity(variables.len());

    for (p, var) in variables.iter().enumerate() {
        let w = weights.map(|w| &w[p]);
        let (_, m_p) = var.shape();
        let mut mean = vec![0.0; m_p];
        for j in 0..m_p {
            let col = var.column(j);
            mean[j] = col.iter().sum::<f64>() / n as f64;
        }

        // Scale = sqrt(mean of column variances)
        let mut mean_var = 0.0;
        for j in 0..m_p {
            let col = var.column(j);
            let var_j: f64 =
                col.iter().map(|&v| (v - mean[j]).powi(2)).sum::<f64>() / (n as f64 - 1.0);
            mean_var += w.map_or(var_j, |w| w[j] * var_j);
        }
        mean_var /= w.map_or(m_p as f64, |w| w.iter().sum());
        let scale = mean_var.sqrt();

        means.push(mean);
        scales.push(scale);
    }

    (means, scales)
}

/// Build the stacked (n x total_cols) centered/scaled matrix.
///
/// CRITICAL: `scales` is taken as `&mut` so that the `scales[p] = 1.0` mutation
/// (applied when `!weighted`) propagates back to the caller. This mutation must
/// be visible in `MfpcaResult.scales` so that `MfpcaResult::project()` and
/// `MfpcaResult::reconstruct()` apply the correct un-scaling.
#[allow(clippy::too_many_arguments)]
fn mfpca_build_stacked(
    variables: &[&FdMatrix],
    means: &[Vec<f64>],
    scales: &mut [f64],
    grid_sizes: &[usize],
    n: usize,
    total_cols: usize,
    weighted: bool,
    scale_threshold: f64,
) -> FdMatrix {
    let mut stacked = FdMatrix::zeros(n, total_cols);
    let mut col_offset = 0;
    for (p, var) in variables.iter().enumerate() {
        let m_p = grid_sizes[p];
        let scale = if weighted && scales[p] > scale_threshold {
            scales[p]
        } else {
            1.0
        };
        // Update scales to reflect actual scaling applied
        if !weighted {
            scales[p] = 1.0;
        }
        for i in 0..n {
            for j in 0..m_p {
                let centered = var[(i, j)] - means[p][j];
                stacked[(i, col_offset + j)] = centered / scale;
            }
        }
        col_offset += m_p;
    }
    stacked
}

/// Extract scores, rotation, eigenvalues, and per-variable eigenfunctions from SVD output.
fn mfpca_extract_components(
    svd: &nalgebra::SVD<f64, nalgebra::Dyn, nalgebra::Dyn>,
    u: &nalgebra::Matrix<
        f64,
        nalgebra::Dyn,
        nalgebra::Dyn,
        nalgebra::VecStorage<f64, nalgebra::Dyn, nalgebra::Dyn>,
    >,
    v_t: &nalgebra::Matrix<
        f64,
        nalgebra::Dyn,
        nalgebra::Dyn,
        nalgebra::VecStorage<f64, nalgebra::Dyn, nalgebra::Dyn>,
    >,
    ncomp: usize,
    n: usize,
    total_cols: usize,
    grid_sizes: &[usize],
) -> Result<(FdMatrix, FdMatrix, Vec<f64>, Vec<FdMatrix>), FdarError> {
    let singular_values: Vec<f64> = svd.singular_values.iter().take(ncomp).copied().collect();

    // Eigenvalues = sv^2 / (n - 1)
    let eigenvalues: Vec<f64> = singular_values
        .iter()
        .map(|&sv| sv * sv / (n as f64 - 1.0))
        .collect();

    // Combined rotation: V[:, :ncomp] (total_cols x ncomp)
    let mut combined_rotation = FdMatrix::zeros(total_cols, ncomp);
    for k in 0..ncomp {
        for j in 0..total_cols {
            combined_rotation[(j, k)] = v_t[(k, j)];
        }
    }

    // Scores: U * S (n x ncomp)
    let mut scores = FdMatrix::zeros(n, ncomp);
    for k in 0..ncomp {
        let sv_k = singular_values[k];
        for i in 0..n {
            scores[(i, k)] = u[(i, k)] * sv_k;
        }
    }

    // Split eigenfunctions by variable
    let mut eigenfunctions = Vec::with_capacity(grid_sizes.len());
    let mut col_off = 0;
    for m_p in grid_sizes {
        let mut ef = FdMatrix::zeros(*m_p, ncomp);
        for k in 0..ncomp {
            for j in 0..*m_p {
                ef[(j, k)] = combined_rotation[(col_off + j, k)];
            }
        }
        col_off += m_p;
        eigenfunctions.push(ef);
    }

    Ok((scores, combined_rotation, eigenvalues, eigenfunctions))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_weights_only_where_the_points_do_not_count_the_same() {
        let even: Vec<f64> = (0..5).map(|j| 2.0 + 0.1 * f64::from(j)).collect();
        let long: Vec<f64> = (0..5).map(|j| 30.0 * f64::from(j)).collect();
        assert!(grid_weights(&[&even, &long]).unwrap().is_none());

        // 5 and 3 points: every variable gets the weight 4.
        let w = grid_weights(&[&even, &long[..3]]).unwrap().unwrap();
        assert_eq!(w, vec![vec![4.0 / 5.0; 5], vec![4.0 / 3.0; 3]]);

        // Spacings 1, 3, 2: cells 1, 2, 2.5, 2 with sum 7.5.
        let w = grid_weights(&[&[0.0, 1.0, 4.0, 6.0]]).unwrap().unwrap();
        for (w, cell) in w[0].iter().zip([1.0, 2.0, 2.5, 2.0]) {
            assert!((w - 4.0 * cell / 7.5).abs() < 1e-14);
        }

        for bad in [
            [0.0, 1.0, f64::NAN, 3.0],
            [0.0, 1.0, 2.0, f64::INFINITY],
            [0.0, 3.0, 1.0, 2.0],
        ] {
            assert!(grid_weights(&[&bad]).is_err());
        }
    }
}
