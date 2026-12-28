//! Scalar-on-function regression with mixed scalar/functional covariates.
//!
//! Implements models of the form:
//! ```text
//! y = α + ∫β(t)X(t)dt + γᵀz + ε
//! ```
//! where X(t) is a functional predictor, z is a vector of scalar covariates,
//! β(t) is the functional coefficient, and γ is the vector of scalar coefficients.
//!
//! # Methods
//!
//! - [`fregre_lm`]: FPC-based functional linear model with optional scalar covariates
//! - [`predict_curve_generic`]: Differentiable single-curve FPCR prediction (generic over `Scalar`)
//! - [`fregre_l1`]: L1 (median) robust functional regression via IRLS
//! - [`fregre_huber`]: Huber M-estimation robust functional regression via IRLS
//! - [`fregre_np_mixed`]: Nonparametric kernel regression with product kernels
//! - [`fregre_plm`]: Partially linear regression, linear effects of covariates and a nonparametric effect of the curve
//! - [`fregre_quantile`]: Quantile regression on FPC scores for one or several levels
//! - [`fregre_cox`]: Cox regression for right-censored times
//! - [`functional_logistic`]: Logistic regression for binary outcomes
//! - [`fregre_cv`]: Cross-validation for number of FPC components
//!
//! # Evaluation grid
//!
//! The FPC-based functions without an `argvals` argument assume a uniform grid on `[0, 1]`.
//! For any other grid use their `*_with_argvals` counterparts, e.g. [`fregre_lm_with_argvals`];
//! otherwise β(t) has the wrong scale and, on a non-uniform grid, the wrong components.
//!
//! # Prediction input
//!
//! New curves must be on the training grid and scalar covariates must have the columns of the fit.
//! Otherwise the `predict_*` functions without a `Result` return NaN; their `try_*` counterparts,
//! e.g. [`try_predict_fregre_lm`], return an error.

use crate::error::FdarError;
use crate::fit_grid::{on_known_grid, sets_on_known_grids, FitGrid};
use crate::linalg::cholesky_solve as linalg_cholesky_solve;
use crate::matrix::FdMatrix;
use crate::regression::{FpcaResult, PlsResult};

mod additive;
mod bootstrap;
mod check_loss;
mod cox;
mod cox_likelihood;
mod cv;
mod fregre_lm;
mod glm;
mod logistic;
mod multi;
mod nonparametric;
mod partially_linear;
mod pls;
mod quantile;
mod robust;
#[cfg(test)]
mod tests;

// Re-export all public items from submodules
pub use additive::{
    fam, fregre_gkam, fregre_gsam, history_index, permutation_test_fam, variable_selection,
    FamConfig, FamResult, GkamConfig, GkamResult, GsamConfig, GsamResult, HistoryIndexConfig,
    HistoryIndexResult, PermTestConfig, PermTestResult, PermTestStatistic, VarSelectConfig,
    VarSelectPenalty, VarSelectResult,
};
pub use bootstrap::{
    bootstrap_ci_fregre_lm, bootstrap_ci_fregre_lm_with_argvals, bootstrap_ci_functional_logistic,
    bootstrap_ci_functional_logistic_with_argvals,
};
pub use cox::{
    fregre_cox, predict_fregre_cox, predict_fregre_cox_survival, CoxTest, CoxTies, FregreCoxResult,
};
pub use cv::{fregre_basis_cv, fregre_np_cv};
pub use fregre_lm::{
    fregre_cv, fregre_cv_with_argvals, fregre_lm, fregre_lm_with_argvals, model_selection_ncomp,
    model_selection_ncomp_with_argvals, predict_curve_generic, predict_fregre_lm,
    try_predict_curve_generic, try_predict_fregre_lm,
};
pub use glm::{functional_glm, functional_glm_with_argvals, predict_functional_glm};
// GlmFamily and FunctionalGlmResult are defined in this module (mod.rs) and
// exported from here directly — no glm:: re-export needed for those types.
pub(crate) use logistic::logistic_log_likelihood;
pub use logistic::{
    functional_logistic, functional_logistic_with_argvals, predict_functional_logistic,
    try_predict_functional_logistic,
};
pub use multi::{fregre_lm_multi, fregre_lm_multi_cv, predict_fregre_lm_multi, MultiCvResult};
pub use nonparametric::{
    fregre_np_from_distances, fregre_np_mixed, predict_fregre_np, predict_fregre_np_from_distances,
    try_predict_fregre_np, try_predict_fregre_np_from_distances,
};
pub use partially_linear::{fregre_plm, predict_fregre_plm, FregrePlmResult};
pub use pls::{fregre_pls, predict_fregre_pls};
pub use quantile::{
    fregre_quantile, predict_fregre_quantile, CrossingQuantiles, FregreQuantileResult,
};
pub use robust::{
    fregre_huber, fregre_huber_with_argvals, fregre_l1, fregre_l1_with_argvals,
    predict_fregre_robust, try_predict_fregre_robust,
};

// ---------------------------------------------------------------------------
// Result types
// ---------------------------------------------------------------------------

/// Result of functional linear regression.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct FregreLmResult {
    /// Intercept α
    pub intercept: f64,
    /// Functional coefficient β(t), evaluated on the original grid (length m)
    pub beta_t: Vec<f64>,
    /// Pointwise standard errors of β(t) (length m), from the full covariance matrix of the coefficients
    pub beta_se: Vec<f64>,
    /// Scalar coefficients γ (one per scalar covariate)
    pub gamma: Vec<f64>,
    /// Fitted values ŷ (length n)
    pub fitted_values: Vec<f64>,
    /// Residuals y - ŷ (length n)
    pub residuals: Vec<f64>,
    /// R² statistic
    pub r_squared: f64,
    /// Adjusted R²
    pub r_squared_adj: f64,
    /// Standard errors of all coefficients (intercept, FPC scores, scalar covariates)
    pub std_errors: Vec<f64>,
    /// Number of FPC components used
    pub ncomp: usize,
    /// FPCA result (for projecting new data)
    pub fpca: FpcaResult,
    /// Regression coefficients on (FPC scores, scalar covariates) — internal
    pub coefficients: Vec<f64>,
    /// Residual standard error
    pub residual_se: f64,
    /// GCV criterion value (if computed)
    pub gcv: f64,
    /// Akaike Information Criterion
    pub aic: f64,
    /// Bayesian Information Criterion
    pub bic: f64,
    /// Evaluation grid of the fit (length m)
    pub argvals: Vec<f64>,
}

/// Result of nonparametric functional regression with mixed predictors.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct FregreNpResult {
    /// Fitted values ŷ (length n)
    pub fitted_values: Vec<f64>,
    /// Residuals y - ŷ (length n)
    pub residuals: Vec<f64>,
    /// R² statistic
    pub r_squared: f64,
    /// Bandwidth for functional distance kernel
    pub h_func: f64,
    /// Bandwidth for scalar covariates kernel
    pub h_scalar: f64,
    /// Leave-one-out CV error
    pub cv_error: f64,
}

/// Result of robust (L1 or Huber) functional regression.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct FregreRobustResult {
    /// Intercept
    pub intercept: f64,
    /// Functional coefficient β(t), evaluated on the original grid (length m)
    pub beta_t: Vec<f64>,
    /// Fitted values ŷ (length n)
    pub fitted_values: Vec<f64>,
    /// Residuals y - ŷ (length n)
    pub residuals: Vec<f64>,
    /// Regression coefficients (intercept, FPC scores, scalar covariates)
    pub coefficients: Vec<f64>,
    /// Number of FPC components used
    pub ncomp: usize,
    /// FPCA result (for projecting new data)
    pub fpca: FpcaResult,
    /// Number of IRLS iterations performed
    pub iterations: usize,
    /// Whether the IRLS algorithm converged
    pub converged: bool,
    /// Final IRLS weights (length n)
    pub weights: Vec<f64>,
    /// R² statistic
    pub r_squared: f64,
}

/// Result of functional logistic regression.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct FunctionalLogisticResult {
    /// Intercept α
    pub intercept: f64,
    /// Functional coefficient β(t), evaluated on the original grid (length m)
    pub beta_t: Vec<f64>,
    /// Pointwise standard errors of β(t) (length m), from the full covariance matrix of the coefficients
    pub beta_se: Vec<f64>,
    /// Scalar coefficients γ (one per scalar covariate)
    pub gamma: Vec<f64>,
    /// Predicted probabilities P(Y=1) (length n)
    pub probabilities: Vec<f64>,
    /// Predicted class labels (0 or 1)
    pub predicted_classes: Vec<usize>,
    /// Number of FPC components used
    pub ncomp: usize,
    /// Classification accuracy on training data
    pub accuracy: f64,
    /// Standard errors of all coefficients (intercept, FPC scores, scalar covariates)
    pub std_errors: Vec<f64>,
    /// Regression coefficients on (FPC scores, scalar covariates) — internal
    pub coefficients: Vec<f64>,
    /// Log-likelihood at convergence
    pub log_likelihood: f64,
    /// Number of IRLS iterations
    pub iterations: usize,
    /// FPCA result (for projecting new data)
    pub fpca: FpcaResult,
    /// Akaike Information Criterion
    pub aic: f64,
    /// Bayesian Information Criterion
    pub bic: f64,
    /// Evaluation grid of the fit (length m)
    pub argvals: Vec<f64>,
}

/// Result of cross-validation for K selection.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct FregreCvResult {
    /// Candidate K values tested
    pub k_values: Vec<usize>,
    /// CV error for each K
    pub cv_errors: Vec<f64>,
    /// Optimal K (minimizing CV error)
    pub optimal_k: usize,
    /// Minimum CV error
    pub min_cv_error: f64,
    /// Out-of-fold predictions at optimal K (length n, each predicted when held out)
    pub oof_predictions: Vec<f64>,
    /// Fold assignment for each observation (0..n_folds)
    pub fold_assignments: Vec<usize>,
    /// Per-fold MSE at optimal K
    pub fold_errors: Vec<f64>,
}

/// Result of PLS-based scalar-on-function regression.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct PlsRegressionResult {
    /// Intercept α: the prediction for the mean curve `pls.x_means` (and scalar covariates 0)
    pub intercept: f64,
    /// Functional coefficient β(t), evaluated on the original grid (length m): the fitted values are
    /// `intercept + ∫ β(t) (x(t) - mean(t)) dt + z'γ`
    pub beta_t: Vec<f64>,
    /// Scalar coefficients γ (one per scalar covariate)
    pub gamma: Vec<f64>,
    /// Fitted values ŷ (length n)
    pub fitted_values: Vec<f64>,
    /// Residuals y - ŷ (length n)
    pub residuals: Vec<f64>,
    /// R² statistic
    pub r_squared: f64,
    /// Adjusted R²
    pub r_squared_adj: f64,
    /// Number of PLS components: `ncomp` as asked for, at most `min(n, m)`. If the data were used up
    /// earlier, the remaining components are zero in `pls` and have the coefficient 0
    pub ncomp: usize,
    /// PLS result (for projecting new data)
    pub pls: PlsResult,
    /// Regression coefficients on (intercept, PLS scores, scalar covariates)
    pub coefficients: Vec<f64>,
    /// Residual standard error
    pub residual_se: f64,
    /// Akaike Information Criterion
    pub aic: f64,
    /// Bayesian Information Criterion
    pub bic: f64,
}

/// Result of multi-predictor functional linear regression.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct MultiFregreLmResult {
    /// Intercept α
    pub intercept: f64,
    /// Functional coefficients beta_k(t) for each predictor, each length m_k.
    pub beta_t: Vec<Vec<f64>>,
    /// Scalar coefficients γ (one per scalar covariate)
    pub gamma: Vec<f64>,
    /// Fitted values ŷ (length n)
    pub fitted_values: Vec<f64>,
    /// Residuals y - ŷ (length n)
    pub residuals: Vec<f64>,
    /// R²
    pub r_squared: f64,
    /// Adjusted R²
    pub r_squared_adj: f64,
    /// Number of FPC components used per functional predictor
    pub ncomp: Vec<usize>,
    /// FPCA results for each functional predictor (for projection)
    pub fpcas: Vec<FpcaResult>,
    /// Regression coefficients [intercept, scores_1..., scores_2..., ..., scalars...]
    pub coefficients: Vec<f64>,
    /// Residual standard error
    pub residual_se: f64,
    /// AIC
    pub aic: f64,
    /// BIC
    pub bic: f64,
}

/// Criterion used for model selection.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SelectionCriterion {
    /// Akaike Information Criterion
    Aic,
    /// Bayesian Information Criterion
    Bic,
    /// Generalized Cross-Validation
    Gcv,
}

/// Result of ncomp model selection.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ModelSelectionResult {
    /// Best number of FPC components by the chosen criterion
    pub best_ncomp: usize,
    /// (ncomp, AIC, BIC, GCV) for each candidate
    pub criteria: Vec<(usize, f64, f64, f64)>,
}

/// Result of bootstrap confidence intervals for β(t).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct BootstrapCiResult {
    /// Pointwise lower bound (length m).
    pub lower: Vec<f64>,
    /// Pointwise upper bound (length m).
    pub upper: Vec<f64>,
    /// Original β(t) estimate (length m).
    pub center: Vec<f64>,
    /// Simultaneous lower bound (sup-norm adjusted, length m).
    pub sim_lower: Vec<f64>,
    /// Simultaneous upper bound (sup-norm adjusted, length m).
    pub sim_upper: Vec<f64>,
    /// Number of bootstrap replicates that converged.
    pub n_boot_success: usize,
}

/// Result of lambda selection for basis regression via cross-validation.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct FregreBasisCvResult {
    /// Optimal smoothing parameter lambda.
    pub optimal_lambda: f64,
    /// Mean CV error for each lambda.
    pub cv_errors: Vec<f64>,
    /// SE of CV error across folds for each lambda.
    pub cv_se: Vec<f64>,
    /// Lambda values tested.
    pub lambda_values: Vec<f64>,
    /// Minimum mean CV error.
    pub min_cv_error: f64,
}

/// Result of bandwidth selection for nonparametric regression via CV.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct FregreNpCvResult {
    /// Optimal bandwidth.
    pub optimal_h: f64,
    /// Mean CV error for each bandwidth.
    pub cv_errors: Vec<f64>,
    /// SE of CV error across folds for each bandwidth.
    pub cv_se: Vec<f64>,
    /// Bandwidth values tested.
    pub h_values: Vec<f64>,
    /// Minimum mean CV error.
    pub min_cv_error: f64,
}

/// Exponential-family distribution for [`functional_glm`].
///
/// Each variant specifies the canonical link function and variance function
/// for one member of the exponential family.
///
/// | Variant   | Link g(μ)  | Inverse link g⁻¹(η) | Variance V(μ) |
/// |-----------|------------|---------------------|--------------|
/// | Binomial  | logit      | sigmoid             | μ(1−μ)       |
/// | Poisson   | log        | exp                 | μ            |
/// | Gamma     | inverse    | 1/η                 | μ²           |
/// | Gaussian  | identity   | η                   | 1            |
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum GlmFamily {
    /// Logit link; binary outcomes (y ∈ {0, 1}).
    Binomial,
    /// Log link; non-negative integer counts (y ∈ {0, 1, 2, …}).
    Poisson,
    /// Inverse link (canonical); strictly positive continuous responses (y > 0).
    Gamma,
    /// Identity link; continuous unbounded responses.
    Gaussian,
}

/// Result of [`functional_glm`] for a scalar response over functional predictors.
///
/// Contains the fitted model parameters, diagnostic statistics, and the embedded
/// [`crate::regression::FpcaResult`] for projecting new data.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FunctionalGlmResult {
    /// Intercept α
    pub intercept: f64,
    /// Functional coefficient β(t), evaluated on the original grid (length m)
    pub beta_t: Vec<f64>,
    /// Pointwise standard errors of β(t) (length m), from the full covariance matrix of the coefficients
    pub beta_se: Vec<f64>,
    /// Scalar coefficients γ (one per scalar covariate)
    pub gamma: Vec<f64>,
    /// Fitted mean values μ = g⁻¹(η) (length n)
    pub fitted_values: Vec<f64>,
    /// Linear predictors η = Xβ (length n)
    pub linear_predictors: Vec<f64>,
    /// Number of FPC components used
    pub ncomp: usize,
    /// All regression coefficients [intercept, γ₁…γ_K, z₁…z_P]
    pub coefficients: Vec<f64>,
    /// Standard errors of all coefficients (intercept, FPC scores, scalar covariates)
    pub std_errors: Vec<f64>,
    /// Log-likelihood at convergence (kernel; see module doc for AIC comparability note)
    pub log_likelihood: f64,
    /// GLM deviance D = 2(LL_saturated − LL_fitted)
    pub deviance: f64,
    /// Number of IRLS iterations performed
    pub iterations: usize,
    /// FPCA result (embedded for projecting new data)
    pub fpca: crate::regression::FpcaResult,
    /// Akaike Information Criterion: −2·log_likelihood + 2·p
    pub aic: f64,
    /// Bayesian Information Criterion: −2·log_likelihood + p·ln(n)
    pub bic: f64,
    /// Exponential-family distribution used for this fit
    pub family: GlmFamily,
}

impl FunctionalGlmResult {
    /// Predict response for new functional data. Delegates to [`predict_functional_glm`].
    ///
    /// # Errors
    ///
    /// Propagates [`FdarError::InvalidDimension`] from [`predict_functional_glm`]
    /// when `new_data` / `new_scalar` shapes do not match the fitted model.
    pub fn predict(
        &self,
        new_data: &FdMatrix,
        new_scalar: Option<&FdMatrix>,
    ) -> Result<Vec<f64>, FdarError> {
        predict_functional_glm(self, new_data, new_scalar)
    }

    /// [`predict`](Self::predict) for curves observed at the points `new_argvals`.
    ///
    /// On the grid of the fit the predictions are the same, bit for bit. Curves on another grid that covers
    /// it are interpolated linearly at its points; see [`fit_grid`](crate::fit_grid) for the accuracy.
    ///
    /// # Errors
    ///
    /// As [`predict`](Self::predict), and as [`curves_on_fit_grid`](crate::fit_grid::curves_on_fit_grid) for the grids; also if
    /// the fit does not know its grid because an older version saved it.
    ///
    /// # Examples
    ///
    /// ```
    /// use fdars_core::matrix::FdMatrix;
    /// use fdars_core::scalar_on_function::*;
    ///
    /// // Curves a + b * t on [0, 4] at 5 points.
    /// let line = |n: usize, first: usize, t: &[f64]| {
    ///     let mut x = FdMatrix::zeros(n, t.len());
    ///     for i in 0..n {
    ///         let u = (i + first) as f64;
    ///         for (j, t) in t.iter().enumerate() {
    ///             x[(i, j)] = (1.7 * u).sin() + (2.9 * u).cos() * t;
    ///         }
    ///     }
    ///     x
    /// };
    /// let t = [0.0, 1.0, 2.0, 3.0, 4.0];
    /// let y: Vec<f64> = (0..20).map(|i| f64::from((1.3 * i as f64).sin() > 0.0)).collect();
    /// let family = GlmFamily::Binomial;
    /// let fit = functional_glm_with_argvals(&line(20, 0, &t), &y, &t, family, None, 2, 25, 1e-6).unwrap();
    ///
    /// // The same new curves at 5 other points get the same predictions.
    /// let t_new = [0.0, 0.1, 0.7, 2.5, 4.0];
    /// let a = fit.predict_with_argvals(&line(3, 50, &t_new), &t_new, None).unwrap();
    /// let b = fit.predict(&line(3, 50, &t), None).unwrap();
    /// assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-10));
    /// ```
    #[must_use = "prediction result should not be discarded"]
    pub fn predict_with_argvals(
        &self,
        new_data: &FdMatrix,
        new_argvals: &[f64],
        new_scalar: Option<&FdMatrix>,
    ) -> Result<Vec<f64>, FdarError> {
        let x = on_known_grid(new_data, new_argvals, self.fit_argvals())?;
        predict_functional_glm(self, &x, new_scalar)
    }
}

// ---------------------------------------------------------------------------
// Shared linear algebra helpers (delegated to crate::linalg)
// ---------------------------------------------------------------------------

// Re-export for use by submodules and explain/ modules that import from
// `crate::scalar_on_function::{cholesky_factor, cholesky_forward_back, compute_xtx}`.
pub(crate) use crate::linalg::cholesky_factor;
pub(crate) use crate::linalg::cholesky_forward_back;
pub(crate) use crate::linalg::compute_xtx;

/// Compute X'y (length p).
fn compute_xty(x: &FdMatrix, y: &[f64]) -> Vec<f64> {
    let (n, p) = x.shape();
    (0..p)
        .map(|k| {
            let mut s = 0.0;
            for i in 0..n {
                s += x[(i, k)] * y[i];
            }
            s
        })
        .collect()
}

/// Solve Ax = b via Cholesky decomposition (A must be symmetric positive definite).
pub(super) fn cholesky_solve(a: &[f64], b: &[f64], p: usize) -> Result<Vec<f64>, FdarError> {
    linalg_cholesky_solve(a, b, p)
}

/// Compute hat matrix diagonal: H_ii = x_i' (X'X)^{-1} x_i, given Cholesky factor L of X'X.
pub(crate) fn compute_hat_diagonal(x: &FdMatrix, l: &[f64]) -> Vec<f64> {
    let (n, p) = x.shape();
    let mut hat_diag = vec![0.0; n];
    for i in 0..n {
        let mut v = vec![0.0; p];
        for j in 0..p {
            v[j] = x[(i, j)];
            for k in 0..j {
                v[j] -= l[j * p + k] * v[k];
            }
            v[j] /= l[j * p + j];
        }
        hat_diag[i] = v.iter().map(|vi| vi * vi).sum();
    }
    hat_diag
}

/// Columns of L^{-1} given the Cholesky factor L of X'X: (X'X)^{-1} has the elements v_j'v_k.
fn inverse_factor(l: &[f64], p: usize) -> Vec<Vec<f64>> {
    let column = |j: usize| {
        let mut v = vec![0.0; p];
        v[j] = 1.0;
        for k in 0..p {
            for kk in 0..k {
                v[k] -= l[k * p + kk] * v[kk];
            }
            v[k] /= l[k * p + k];
        }
        v
    };
    (0..p).map(column).collect()
}

/// Standard errors sqrt(sigma² (X'X)^{-1}_jj) of the coefficients and of β(t), given the Cholesky factor L
/// of X'X with the scores of the components in the columns 1 to `ncomp`.
fn ols_standard_errors(
    l: &[f64],
    p: usize,
    sigma2: f64,
    rotation: &FdMatrix,
    ncomp: usize,
) -> (Vec<f64>, Vec<f64>) {
    let inverse = inverse_factor(l, p);
    let std_errors = inverse
        .iter()
        .map(|v| (sigma2 * v.iter().map(|vi| vi * vi).sum::<f64>()).sqrt())
        .collect();
    let mut covariance = FdMatrix::zeros(ncomp, ncomp);
    for (k, v) in inverse[1..=ncomp].iter().enumerate() {
        for (j, w) in inverse[1..=ncomp].iter().enumerate() {
            covariance[(k, j)] = v.iter().zip(w).map(|(a, b)| a * b).sum();
        }
    }
    let sigma = sigma2.sqrt();
    let beta_se = beta_standard_errors(&covariance, rotation, ncomp);
    (std_errors, beta_se.iter().map(|se| sigma * se).collect())
}

// ---------------------------------------------------------------------------
// Design matrix and coefficient recovery
// ---------------------------------------------------------------------------

/// Build design matrix: \[1, ξ_1, ..., ξ_K, z_1, ..., z_p\].
/// Validate inputs for fregre_lm / functional_logistic.
fn validate_fregre_inputs(
    n: usize,
    m: usize,
    y: &[f64],
    scalar_covariates: Option<&FdMatrix>,
) -> Result<(), FdarError> {
    if n < 3 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "at least 3 rows".to_string(),
            actual: format!("{n}"),
        });
    }
    if m == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "at least 1 column".to_string(),
            actual: "0".to_string(),
        });
    }
    if y.len() != n {
        return Err(FdarError::InvalidDimension {
            parameter: "y",
            expected: format!("{n}"),
            actual: format!("{}", y.len()),
        });
    }
    if let Some(sc) = scalar_covariates {
        if sc.nrows() != n {
            return Err(FdarError::InvalidDimension {
                parameter: "scalar_covariates",
                expected: format!("{n} rows"),
                actual: format!("{} rows", sc.nrows()),
            });
        }
    }
    Ok(())
}

/// Resolve ncomp: auto-select via CV if 0, otherwise clamp.
fn resolve_ncomp(
    ncomp: usize,
    data: &FdMatrix,
    y: &[f64],
    argvals: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    n: usize,
    m: usize,
) -> Result<usize, FdarError> {
    if ncomp == 0 {
        let k_max = m.min(n - 1).min(20);
        let cv = fregre_cv_with_argvals(data, y, argvals, scalar_covariates, 1, k_max, 5)?;
        Ok(cv.optimal_k)
    } else {
        Ok(ncomp.min(n - 1).min(m))
    }
}

pub(crate) fn build_design_matrix(
    fpca_scores: &FdMatrix,
    ncomp: usize,
    scalar_covariates: Option<&FdMatrix>,
    n: usize,
) -> FdMatrix {
    let p_scalar = scalar_covariates.map_or(0, super::matrix::FdMatrix::ncols);
    let p_total = 1 + ncomp + p_scalar;
    let mut design = FdMatrix::zeros(n, p_total);
    for i in 0..n {
        design[(i, 0)] = 1.0;
        for k in 0..ncomp {
            design[(i, 1 + k)] = fpca_scores[(i, k)];
        }
        if let Some(sc) = scalar_covariates {
            for j in 0..p_scalar {
                design[(i, 1 + ncomp + j)] = sc[(i, j)];
            }
        }
    }
    design
}

/// Components whose scores are only rounding errors of the curves: the curves have fewer components.
///
/// Such a column is independent of the others, so [`cholesky_factor`] does not find it.
fn rounding_scores(fpca: &crate::regression::FpcaResult, ncomp: usize) -> Vec<usize> {
    let n = fpca.scores.nrows() as f64;
    let ss: Vec<f64> = (0..ncomp)
        .map(|k| fpca.scores.column(k).iter().map(|v| v * v).sum())
        .collect();
    let largest = ss.iter().copied().fold(0.0, f64::max);
    let mean_ss: f64 = fpca
        .mean
        .iter()
        .zip(&fpca.weights)
        .map(|(v, w)| n * v * v * w)
        .sum();
    // Squares of 1e-10 and 1e-14.
    let limit = (1e-20 * largest).max(1e-28 * mean_ss);
    (0..ncomp).filter(|&k| ss[k] <= limit).collect()
}

/// Set the score columns of [`rounding_scores`] to 0 in a design matrix, in which they start at
/// column `first`. The design is singular then.
fn clear_rounding_scores(
    design: &mut FdMatrix,
    first: usize,
    fpca: &crate::regression::FpcaResult,
    ncomp: usize,
) {
    for k in rounding_scores(fpca, ncomp) {
        design.column_mut(first + k).fill(0.0);
    }
}

/// Recover functional coefficient β(t) = Σ_k γ_k φ_k(t).
fn recover_beta_t(fpc_coeffs: &[f64], rotation: &FdMatrix, m: usize) -> Vec<f64> {
    let ncomp = fpc_coeffs.len();
    let mut beta_t = vec![0.0; m];
    for k in 0..ncomp {
        for j in 0..m {
            beta_t[j] += fpc_coeffs[k] * rotation[(j, k)];
        }
    }
    beta_t
}

/// Pointwise standard errors of β(t) = Σ_k b_k φ_k(t), the roots of Σ_k Σ_l φ_k(t) Cov(b_k, b_l) φ_l(t).
///
/// The first `ncomp` rows and columns of `covariance` belong to the coefficients b. The covariances are not 0
/// if there are scalar covariates, or weights as in a GLM.
fn beta_standard_errors(covariance: &FdMatrix, rotation: &FdMatrix, ncomp: usize) -> Vec<f64> {
    (0..rotation.nrows())
        .map(|j| {
            let mut variance = 0.0;
            for k in 0..ncomp {
                for l in 0..ncomp {
                    variance += rotation[(j, k)] * covariance[(k, l)] * rotation[(j, l)];
                }
            }
            // Negative only by rounding errors. NaN stays NaN.
            if variance < 0.0 {
                0.0
            } else {
                variance.sqrt()
            }
        })
        .collect()
}

/// Compute fitted values ŷ = X β.
fn compute_fitted(design: &FdMatrix, coeffs: &[f64]) -> Vec<f64> {
    let (n, p) = design.shape();
    (0..n)
        .map(|i| {
            let mut yhat = 0.0;
            for j in 0..p {
                yhat += design[(i, j)] * coeffs[j];
            }
            yhat
        })
        .collect()
}

/// Compute R² and adjusted R².
fn compute_r_squared(y: &[f64], residuals: &[f64], p_total: usize) -> (f64, f64) {
    let n = y.len();
    let y_mean = y.iter().sum::<f64>() / n as f64;
    let ss_tot: f64 = y.iter().map(|&yi| (yi - y_mean).powi(2)).sum();
    let ss_res: f64 = residuals.iter().map(|r| r * r).sum();
    let r_squared =
        crate::linalg::r_squared_unless_constant(ss_res, ss_tot, crate::linalg::sum_of_squares(y));
    let df_model = (p_total - 1) as f64;
    let r_squared_adj = if n as f64 - df_model - 1.0 > 0.0 {
        1.0 - (1.0 - r_squared) * (n as f64 - 1.0) / (n as f64 - df_model - 1.0)
    } else {
        r_squared
    };
    (r_squared, r_squared_adj)
}

// ---------------------------------------------------------------------------
// OLS solver
// ---------------------------------------------------------------------------

/// Solve ordinary least squares: min ||Xb - y||² via normal equations with Cholesky.
/// Returns (coefficients, hat_matrix_diagonal) or error if singular.
fn ols_solve(x: &FdMatrix, y: &[f64]) -> Result<(Vec<f64>, Vec<f64>), FdarError> {
    let (n, p) = x.shape();
    if n < p || p == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "design matrix",
            expected: format!("n >= p and p > 0 (p={p})"),
            actual: format!("n={n}, p={p}"),
        });
    }
    let xtx = compute_xtx(x);
    let xty = compute_xty(x, y);
    let l = cholesky_factor(&xtx, p)?;
    let b = cholesky_forward_back(&l, &xty, p);
    let hat_diag = compute_hat_diagonal(x, &l);
    Ok((b, hat_diag))
}

/// Sigmoid function: 1 / (1 + exp(-x))
pub(crate) fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

// ---------------------------------------------------------------------------
// Predict methods on result structs
// ---------------------------------------------------------------------------

impl FregreLmResult {
    /// Predict new responses. Delegates to [`predict_fregre_lm`], so input that does
    /// not match the fit gives NaN.
    pub fn predict(&self, new_data: &FdMatrix, new_scalar: Option<&FdMatrix>) -> Vec<f64> {
        predict_fregre_lm(self, new_data, new_scalar)
    }

    /// Fallible counterpart of [`predict`](Self::predict). Delegates to [`try_predict_fregre_lm`].
    ///
    /// # Errors
    ///
    /// Returns [`FdarError::InvalidDimension`] if `new_data` or `new_scalar` does not match the
    /// fit.
    pub fn try_predict(
        &self,
        new_data: &FdMatrix,
        new_scalar: Option<&FdMatrix>,
    ) -> Result<Vec<f64>, FdarError> {
        try_predict_fregre_lm(self, new_data, new_scalar)
    }

    /// [`try_predict`](Self::try_predict) for curves observed at the points `new_argvals`.
    ///
    /// On the grid of the fit the predictions are the same, bit for bit. Curves on another grid that covers
    /// it are interpolated linearly at its points; see [`fit_grid`](crate::fit_grid) for the accuracy.
    ///
    /// # Errors
    ///
    /// As [`try_predict`](Self::try_predict), and as [`curves_on_fit_grid`](crate::fit_grid::curves_on_fit_grid) for the grids; also if
    /// the fit does not know its grid because an older version saved it.
    ///
    /// # Examples
    ///
    /// ```
    /// use fdars_core::matrix::FdMatrix;
    /// use fdars_core::scalar_on_function::*;
    ///
    /// // Curves a + b * t on [0, 4] at 5 points.
    /// let line = |n: usize, first: usize, t: &[f64]| {
    ///     let mut x = FdMatrix::zeros(n, t.len());
    ///     for i in 0..n {
    ///         let u = (i + first) as f64;
    ///         for (j, t) in t.iter().enumerate() {
    ///             x[(i, j)] = (1.7 * u).sin() + (2.9 * u).cos() * t;
    ///         }
    ///     }
    ///     x
    /// };
    /// let t = [0.0, 1.0, 2.0, 3.0, 4.0];
    /// let y: Vec<f64> = (0..20).map(|i| (1.3 * i as f64).sin()).collect();
    /// let fit = fregre_lm_with_argvals(&line(20, 0, &t), &y, &t, None, 2).unwrap();
    ///
    /// // The same new curves at 5 other points get the same predictions.
    /// let t_new = [0.0, 0.1, 0.7, 2.5, 4.0];
    /// let a = fit.predict_with_argvals(&line(3, 50, &t_new), &t_new, None).unwrap();
    /// let b = fit.try_predict(&line(3, 50, &t), None).unwrap();
    /// assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-10));
    /// ```
    #[must_use = "prediction result should not be discarded"]
    pub fn predict_with_argvals(
        &self,
        new_data: &FdMatrix,
        new_argvals: &[f64],
        new_scalar: Option<&FdMatrix>,
    ) -> Result<Vec<f64>, FdarError> {
        let x = on_known_grid(new_data, new_argvals, self.fit_argvals())?;
        try_predict_fregre_lm(self, &x, new_scalar)
    }
}

impl FregreRobustResult {
    /// Predict new responses. Delegates to [`predict_fregre_robust`], so input that does
    /// not match the fit gives NaN.
    pub fn predict(&self, new_data: &FdMatrix, new_scalar: Option<&FdMatrix>) -> Vec<f64> {
        predict_fregre_robust(self, new_data, new_scalar)
    }

    /// Fallible counterpart of [`predict`](Self::predict). Delegates to [`try_predict_fregre_robust`].
    ///
    /// # Errors
    ///
    /// Returns [`FdarError::InvalidDimension`] if `new_data` or `new_scalar` does not match the
    /// fit.
    pub fn try_predict(
        &self,
        new_data: &FdMatrix,
        new_scalar: Option<&FdMatrix>,
    ) -> Result<Vec<f64>, FdarError> {
        try_predict_fregre_robust(self, new_data, new_scalar)
    }

    /// [`try_predict`](Self::try_predict) for curves observed at the points `new_argvals`.
    ///
    /// On the grid of the fit the predictions are the same, bit for bit. Curves on another grid that covers
    /// it are interpolated linearly at its points; see [`fit_grid`](crate::fit_grid) for the accuracy.
    ///
    /// # Errors
    ///
    /// As [`try_predict`](Self::try_predict), and as [`curves_on_fit_grid`](crate::fit_grid::curves_on_fit_grid) for the grids; also if
    /// the fit does not know its grid because an older version saved it.
    ///
    /// # Examples
    ///
    /// ```
    /// use fdars_core::matrix::FdMatrix;
    /// use fdars_core::scalar_on_function::*;
    ///
    /// // Curves a + b * t on [0, 4] at 5 points.
    /// let line = |n: usize, first: usize, t: &[f64]| {
    ///     let mut x = FdMatrix::zeros(n, t.len());
    ///     for i in 0..n {
    ///         let u = (i + first) as f64;
    ///         for (j, t) in t.iter().enumerate() {
    ///             x[(i, j)] = (1.7 * u).sin() + (2.9 * u).cos() * t;
    ///         }
    ///     }
    ///     x
    /// };
    /// let t = [0.0, 1.0, 2.0, 3.0, 4.0];
    /// let y: Vec<f64> = (0..20).map(|i| (1.3 * i as f64).sin()).collect();
    /// let fit = fregre_l1_with_argvals(&line(20, 0, &t), &y, &t, None, 2).unwrap();
    ///
    /// // The same new curves at 5 other points get the same predictions.
    /// let t_new = [0.0, 0.1, 0.7, 2.5, 4.0];
    /// let a = fit.predict_with_argvals(&line(3, 50, &t_new), &t_new, None).unwrap();
    /// let b = fit.try_predict(&line(3, 50, &t), None).unwrap();
    /// assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-10));
    /// ```
    #[must_use = "prediction result should not be discarded"]
    pub fn predict_with_argvals(
        &self,
        new_data: &FdMatrix,
        new_argvals: &[f64],
        new_scalar: Option<&FdMatrix>,
    ) -> Result<Vec<f64>, FdarError> {
        let x = on_known_grid(new_data, new_argvals, self.fit_argvals())?;
        try_predict_fregre_robust(self, &x, new_scalar)
    }
}

impl FunctionalLogisticResult {
    /// Predict P(Y=1) for new data. Delegates to [`predict_functional_logistic`], so input that does
    /// not match the fit gives NaN.
    pub fn predict(&self, new_data: &FdMatrix, new_scalar: Option<&FdMatrix>) -> Vec<f64> {
        predict_functional_logistic(self, new_data, new_scalar)
    }

    /// Fallible counterpart of [`predict`](Self::predict). Delegates to [`try_predict_functional_logistic`].
    ///
    /// # Errors
    ///
    /// Returns [`FdarError::InvalidDimension`] if `new_data` or `new_scalar` does not match the
    /// fit.
    pub fn try_predict(
        &self,
        new_data: &FdMatrix,
        new_scalar: Option<&FdMatrix>,
    ) -> Result<Vec<f64>, FdarError> {
        try_predict_functional_logistic(self, new_data, new_scalar)
    }

    /// [`try_predict`](Self::try_predict) for curves observed at the points `new_argvals`.
    ///
    /// On the grid of the fit the predictions are the same, bit for bit. Curves on another grid that covers
    /// it are interpolated linearly at its points; see [`fit_grid`](crate::fit_grid) for the accuracy.
    ///
    /// # Errors
    ///
    /// As [`try_predict`](Self::try_predict), and as [`curves_on_fit_grid`](crate::fit_grid::curves_on_fit_grid) for the grids; also if
    /// the fit does not know its grid because an older version saved it.
    ///
    /// # Examples
    ///
    /// ```
    /// use fdars_core::matrix::FdMatrix;
    /// use fdars_core::scalar_on_function::*;
    ///
    /// // Curves a + b * t on [0, 4] at 5 points.
    /// let line = |n: usize, first: usize, t: &[f64]| {
    ///     let mut x = FdMatrix::zeros(n, t.len());
    ///     for i in 0..n {
    ///         let u = (i + first) as f64;
    ///         for (j, t) in t.iter().enumerate() {
    ///             x[(i, j)] = (1.7 * u).sin() + (2.9 * u).cos() * t;
    ///         }
    ///     }
    ///     x
    /// };
    /// let t = [0.0, 1.0, 2.0, 3.0, 4.0];
    /// let y: Vec<f64> = (0..20).map(|i| f64::from((1.3 * i as f64).sin() > 0.0)).collect();
    /// let fit = functional_logistic_with_argvals(&line(20, 0, &t), &y, &t, None, 2, 25, 1e-6).unwrap();
    ///
    /// // The same new curves at 5 other points get the same predictions.
    /// let t_new = [0.0, 0.1, 0.7, 2.5, 4.0];
    /// let a = fit.predict_with_argvals(&line(3, 50, &t_new), &t_new, None).unwrap();
    /// let b = fit.try_predict(&line(3, 50, &t), None).unwrap();
    /// assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-10));
    /// ```
    #[must_use = "prediction result should not be discarded"]
    pub fn predict_with_argvals(
        &self,
        new_data: &FdMatrix,
        new_argvals: &[f64],
        new_scalar: Option<&FdMatrix>,
    ) -> Result<Vec<f64>, FdarError> {
        let x = on_known_grid(new_data, new_argvals, self.fit_argvals())?;
        try_predict_functional_logistic(self, &x, new_scalar)
    }
}

impl PlsRegressionResult {
    /// [`predict_fregre_pls`] for curves observed at the points `new_argvals`.
    ///
    /// On the grid of the fit the predictions are the same, bit for bit. Curves on another grid that covers
    /// it are interpolated linearly at its points; see [`fit_grid`](crate::fit_grid) for the accuracy.
    ///
    /// # Errors
    ///
    /// As [`predict_fregre_pls`], and as [`curves_on_fit_grid`](crate::fit_grid::curves_on_fit_grid) for the grids; also if
    /// the fit does not know its grid because an older version saved it.
    ///
    /// # Examples
    ///
    /// ```
    /// use fdars_core::matrix::FdMatrix;
    /// use fdars_core::scalar_on_function::*;
    ///
    /// // Curves a + b * t on [0, 4] at 5 points.
    /// let line = |n: usize, first: usize, t: &[f64]| {
    ///     let mut x = FdMatrix::zeros(n, t.len());
    ///     for i in 0..n {
    ///         let u = (i + first) as f64;
    ///         for (j, t) in t.iter().enumerate() {
    ///             x[(i, j)] = (1.7 * u).sin() + (2.9 * u).cos() * t;
    ///         }
    ///     }
    ///     x
    /// };
    /// let t = [0.0, 1.0, 2.0, 3.0, 4.0];
    /// let y: Vec<f64> = (0..20).map(|i| (1.3 * i as f64).sin()).collect();
    /// let fit = fregre_pls(&line(20, 0, &t), &y, &t, 2, None).unwrap();
    ///
    /// // The same new curves at 5 other points get the same predictions.
    /// let t_new = [0.0, 0.1, 0.7, 2.5, 4.0];
    /// let a = fit.predict_with_argvals(&line(3, 50, &t_new), &t_new, None).unwrap();
    /// let b = predict_fregre_pls(&fit, &line(3, 50, &t), None).unwrap();
    /// assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-10));
    /// ```
    #[must_use = "prediction result should not be discarded"]
    pub fn predict_with_argvals(
        &self,
        new_data: &FdMatrix,
        new_argvals: &[f64],
        new_scalar: Option<&FdMatrix>,
    ) -> Result<Vec<f64>, FdarError> {
        let x = on_known_grid(new_data, new_argvals, self.fit_argvals())?;
        predict_fregre_pls(self, &x, new_scalar)
    }
}

impl MultiFregreLmResult {
    /// Predict new responses. Delegates to [`predict_fregre_lm_multi`].
    ///
    /// # Errors
    ///
    /// Returns [`FdarError`] if prediction fails due to dimension mismatches.
    pub fn predict(
        &self,
        new_predictors: &[&FdMatrix],
        new_scalar: Option<&FdMatrix>,
    ) -> Result<Vec<f64>, FdarError> {
        predict_fregre_lm_multi(self, new_predictors, new_scalar)
    }

    /// [`predict`](Self::predict) for predictors observed at the points `new_argvals`, one grid per predictor.
    ///
    /// On the grids of the fit the predictions are the same, bit for bit. Curves on another grid that covers
    /// that of the fit are interpolated linearly at its points; see [`fit_grid`](crate::fit_grid) for the
    /// accuracy.
    ///
    /// # Errors
    ///
    /// As [`predict`](Self::predict), and as [`curves_on_fit_grid`](crate::fit_grid::curves_on_fit_grid) for
    /// the grids of each predictor.
    ///
    /// # Examples
    ///
    /// ```
    /// use fdars_core::matrix::FdMatrix;
    /// use fdars_core::scalar_on_function::fregre_lm_multi;
    ///
    /// // Curves c * t.
    /// let line = |c: &[f64], t: &[f64]| {
    ///     let values = t.iter().flat_map(|t| c.iter().map(move |c| c * t)).collect();
    ///     FdMatrix::from_column_major(values, c.len(), t.len()).unwrap()
    /// };
    /// let (t1, t2) = ([0.0, 1.0, 2.0, 3.0], [5.0, 6.0, 7.0]);
    /// let (c1, c2) = ([1.0, 2.0, 4.0, 3.0, 0.0], [1.0, 0.0, 2.0, 5.0, 1.0]);
    /// let y = [1.0, 4.0, 6.0, 1.0, -1.0]; // 2 * c1 - c2
    /// let (x1, x2) = (line(&c1, &t1), line(&c2, &t2));
    /// let fit = fregre_lm_multi(&[(&x1, &t1[..], 1), (&x2, &t2[..], 1)], &y, None).unwrap();
    ///
    /// let (s1, s2) = ([0.0, 0.5, 2.5, 3.0], [4.0, 5.5, 7.0]);
    /// let (n1, n2) = (line(&[3.0], &s1), line(&[2.0], &s2));
    /// let p = fit.predict_with_argvals(&[&n1, &n2], &[&s1, &s2], None).unwrap();
    /// assert!((p[0] - 4.0).abs() < 1e-10);
    /// ```
    #[must_use = "prediction result should not be discarded"]
    pub fn predict_with_argvals(
        &self,
        new_predictors: &[&FdMatrix],
        new_argvals: &[&[f64]],
        new_scalar: Option<&FdMatrix>,
    ) -> Result<Vec<f64>, FdarError> {
        let grids: Vec<_> = self.fpcas.iter().map(FitGrid::fit_argvals).collect();
        let x = sets_on_known_grids(new_predictors, new_argvals, &grids)?;
        predict_fregre_lm_multi(self, &x.iter().collect::<Vec<_>>(), new_scalar)
    }
}
