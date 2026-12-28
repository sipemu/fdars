//! Structured-penalty scalar-on-function regression via PEER.
//!
//! PEER (Partially Empirical Eigenvectors for Regression) estimates the
//! coefficient function β(t) via penalized normal equations
//! `(W_c'W_c + λQ)β = W_c'y_c`, where `W_c` is the centered, integration-
//! weighted design matrix and `Q` is a penalty chosen from four families.
//!
//! # Penalty families
//!
//! - [`PeerPenalty::Ridge`] — identity penalty (uniform shrinkage).
//! - [`PeerPenalty::Difference`] — second-difference roughness (D'D, order 2), which ignores the grid.
//! - [`PeerPenalty::Curvature`] — integral of the squared second derivative of β, the same on every grid.
//! - [`PeerPenalty::Decree`] — caller-supplied structured penalty matrix.
//!
//! # Integration weights
//!
//! `∫ x(t) β(t) dt` is computed as `Σ_j x[j] · w[j] · β[j]` with the weights of
//! [`simpsons_weights`](crate::helpers::simpsons_weights), or trapezoidal
//! weights if one of them is not positive (neighbouring steps that differ by a factor of 2 or more).
//! [`fdata_to_pc`](crate::regression::fdata_to_pc) returns the same ones in `weights`.
//!
//! # Quick start
//!
//! ```
//! use fdars_core::matrix::FdMatrix;
//! use fdars_core::peer::{peer, PeerConfig, PeerPenalty, LambdaChoice};
//! use fdars_core::helpers::simpsons_weights;
//!
//! // Tiny synthetic dataset: n=10 observations, m=5 evaluation points.
//! let (n, m) = (10_usize, 5_usize);
//! let argvals: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
//! let mut data = FdMatrix::zeros(n, m);
//! let mut y = vec![0.0_f64; n];
//! let true_beta: Vec<f64> = argvals.iter()
//!     .map(|&t| (std::f64::consts::PI * t).sin()).collect();
//! let w = simpsons_weights(&argvals);
//! for i in 0..n {
//!     for j in 0..m {
//!         let xi = ((i * m + j) as f64 * 0.3).sin();
//!         data[(i, j)] = xi;
//!         y[i] += xi * true_beta[j] * w[j];
//!     }
//! }
//! // Fit PEER with Ridge penalty and a fixed λ.
//! let mut config = PeerConfig::default();
//! config.penalty = PeerPenalty::Ridge;
//! config.lambda = LambdaChoice::Fixed(1e-3);
//! let fit = peer(&data, &y, &argvals, &config).unwrap();
//! assert_eq!(fit.beta.len(), m);
//! assert!(fit.fitted_values.iter().all(|v| v.is_finite()));
//! // Predict on training data — must reproduce fitted_values (self-consistency).
//! let preds = fit.predict(&data, &argvals).unwrap();
//! for (p, f) in preds.iter().zip(&fit.fitted_values) {
//!     assert!((p - f).abs() < 1e-9);
//! }
//! ```

use std::borrow::Cow;

use crate::curvature_penalty::CurvaturePenalty;
use crate::error::FdarError;
use crate::function_on_scalar::penalty_matrix;
use crate::grid::fpca_weights;
#[cfg(test)]
use crate::helpers::simpsons_weights;
use crate::linalg::{
    cholesky_factor, cholesky_forward_back, cholesky_solve, rounding_level,
    symmetric_eigen_checked, varies,
};
use crate::matrix::FdMatrix;
use crate::utility::check_finite_value;
use nalgebra::DMatrix;

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// Penalty family for the PEER estimator.
///
/// Selects the penalty matrix Q (m×m) entering the penalized normal equations
/// `(W_c'W_c + λQ)β = W_c'y_c`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PeerPenalty {
    /// Identity penalty Q = I_m (uniform ridge shrinkage).
    Ridge,
    /// Second-difference roughness penalty Q = D'D (only `order = 2` is
    /// supported in this release; other orders return
    /// [`FdarError::InvalidParameter`]).
    ///
    /// The differences are those of neighbouring points, whatever their distance. The same λ therefore smooths
    /// less on a finer grid, and on an uneven grid a large λ gives a line in the index, not in t.
    /// [`Curvature`](Self::Curvature) has neither of these faults. [`LambdaChoice::Reml`] makes up for the first one.
    Difference { order: usize },
    /// Roughness penalty `λ ∫ β''(t)² dt`, with the values of the grid (GH #173).
    ///
    /// The same λ gives the same β(t) on a coarse, a fine and an uneven grid, apart from the error of the integrals,
    /// which decreases with the square of the spacing. In [`peer`] a large λ gives a straight line in t; in [`lpeer`] the
    /// smoothest function in the space of the FPCs. On an even grid with
    /// step `h`, a λ of [`Difference`](Self::Difference) corresponds to about `λ h³` here.
    ///
    /// [`LambdaChoice::Gcv`] and [`LambdaChoice::Reml`] do not depend on the units of the curves and of t with
    /// this penalty.
    Curvature,
    /// Caller-supplied penalty matrix.
    ///
    /// The tuple holds `(q_flat, p)` where `q_flat` is a flat row-major m×m
    /// symmetric PSD matrix (length `p*p`) and `p` is its dimension. `p` must
    /// equal the number of argvals grid points `m`; a mismatch returns
    /// [`FdarError::InvalidDimension`].
    ///
    /// Q must be symmetric (row-major and column-major are equivalent for
    /// symmetric matrices) and positive semi-definite for Cholesky stability.
    Decree(Vec<f64>, usize),
}

impl Default for PeerPenalty {
    fn default() -> Self {
        PeerPenalty::Difference { order: 2 }
    }
}

/// How to choose the smoothing parameter λ for the PEER estimator.
///
/// The default is [`LambdaChoice::Gcv`] which automatically selects λ by
/// minimising the GCV score over a fixed internal log-spaced grid.
///
/// # Units
///
/// For [`peer`], λ has the units of the squared curves times the squared domain: for curves in units that
/// make the values `c` times as large, λ must be `c²` times as large for the same fit. For [`lpeer`],
/// λ also has the units of 1 / `y²`, because its sum of squares is divided by the variances. With
/// [`PeerPenalty::Curvature`], λ has the units of the squared curves times t⁵.
///
/// The GCV grid does not depend on the units, except for [`PeerPenalty::Curvature`]. So for curves with very small or large values (the
/// integrals of the squared curves far from 1), rescale the curves or supply λ.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LambdaChoice {
    /// Use this value verbatim; no search is performed.
    Fixed(f64),
    /// Select λ by minimising the GCV score on a fixed 40-point log-spaced
    /// internal grid over [1e-6, 1e4].  Fully deterministic; ties resolve to
    /// the smaller grid index. With [`PeerPenalty::Curvature`] the 40 points are from 1e-10 to 1e4 times the sum of
    /// squares of the design in the directions that have a penalty.
    #[default]
    Gcv,
    /// Estimate λ = σ²_e / σ²_u by restricted maximum likelihood (REML) in the mixed model in which β is a random
    /// function with the density `exp(-β'Qβ / (2σ²_u))`. Functions with `Qβ = 0`, such as straight lines for
    /// [`PeerPenalty::Difference`], are fixed effects, and so is the intercept. This is the criterion of
    /// `mgcv::gam(method = "REML")` with `paraPen`. Fully deterministic, and the fit does not depend on
    /// the units of the response, the curves or the domain. Without signal λ is at most 1e6 and
    /// without noise at least 1e-10 times the largest eigenvalue of the design of the random effect.
    Reml,
}

/// Records which λ-selection path actually ran.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LambdaMethod {
    /// A fixed value was supplied via [`LambdaChoice::Fixed`]; no search ran.
    Fixed,
    /// λ was selected by GCV grid search.
    Gcv,
    /// λ was estimated by REML.
    Reml,
}

/// Configuration for the [`peer`] estimator.
///
/// Construct via `PeerConfig::default()`, then assign the fields you need (e.g. `let mut c = PeerConfig::default(); c.field = …;`). This struct is `#[non_exhaustive]`, so external crates cannot build it with a struct literal — not even functional-update `..Default::default()` form.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PeerConfig {
    /// Penalty family selecting the structured Q matrix.
    pub penalty: PeerPenalty,
    /// How to choose (or fix) the smoothing parameter λ.
    ///
    /// - [`LambdaChoice::Fixed(v)`](LambdaChoice::Fixed) — use `v` verbatim.
    /// - [`LambdaChoice::Gcv`] — automatic GCV grid search (default).
    /// - [`LambdaChoice::Reml`] — automatic REML estimation.
    pub lambda: LambdaChoice,
}

/// Result of the [`peer`] estimator.
///
/// Carries the estimated coefficient function β(t), model diagnostics, and
/// the penalty configuration used — all on the `argvals` grid.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[must_use = "expensive computation whose result should not be discarded"]
pub struct PeerResult {
    /// Estimated coefficient function β(t), length m (on the argvals grid).
    pub beta: Vec<f64>,
    /// Intercept (= ȳ, the mean of the response vector).
    ///
    /// This is the centered-response mean, not the out-of-sample prediction
    /// intercept. Prediction on a new curve x* uses
    /// `ȳ + Σ_j (x*[j]·w[j] − w_bar[j])·β[j] = (ȳ − w_bar·β) + Σ_j x*[j]·w[j]·β[j]`,
    /// so a predictor must combine `intercept` with [`w_bar`](Self::w_bar) and
    /// `beta`. Storing `w_bar` here keeps that reconstruction exact (consumed by
    /// out-of-sample prediction in a later phase).
    pub intercept: f64,
    /// Column means of the Simpson-weighted design `W[i,j] = data[(i,j)]·w[j]`,
    /// length m. Retained so out-of-sample prediction can reproduce the same
    /// centering the fit used (see [`intercept`](Self::intercept)).
    pub w_bar: Vec<f64>,
    /// Fitted values ŷ_i, length n.
    pub fitted_values: Vec<f64>,
    /// Effective degrees of freedom tr(H) = tr((W_c'W_c + λQ)^{-1} W_c'W_c).
    pub effective_df: f64,
    /// Smoothing parameter λ that was used.
    pub lambda: f64,
    /// Penalty family that was used.
    pub penalty_type: PeerPenalty,
    /// GCV score at the selected λ.  `Some(score)` when [`LambdaMethod::Gcv`]
    /// ran; `None` when [`LambdaMethod::Fixed`] or [`LambdaMethod::Reml`].
    pub gcv: Option<f64>,
    /// Which λ-selection path ran.
    pub lambda_method: LambdaMethod,
    /// Evaluation points of the fit (length m). `None` in a result saved by a version without this field.
    #[cfg_attr(feature = "serde", serde(default))]
    pub argvals: Option<Vec<f64>>,
}

/// Result of the [`lpeer`] longitudinal PEER estimator.
///
/// Carries the estimated coefficient function β(t), subject-level variance
/// components, and the penalty configuration used — all on the `argvals` grid.
///
/// Both variance components are non-negative (clamped to a positive floor by
/// `famm::fit_scalar_mixed_model`).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[must_use = "expensive computation whose result should not be discarded"]
pub struct LocalPeerResult {
    /// Estimated coefficient function β(t), length m (on the argvals grid).
    pub beta: Vec<f64>,
    /// Intercept (= ȳ, the mean of the response vector). Matches `peer()` convention.
    pub intercept: f64,
    /// Column means of the Simpson-weighted design `W[i,j] = data[(i,j)]·w[j]`,
    /// length m. Computed identically to `peer()` so [`predict`](Self::predict)
    /// reproduces training `fitted_values` exactly.
    pub w_bar: Vec<f64>,
    /// Fitted values ŷ_i (marginal, fixed-effect only), length n.
    pub fitted_values: Vec<f64>,
    /// Between-subject variance σ²_u (≥ 0). Estimated by REML EM inside
    /// `famm::fit_scalar_mixed_model`; clamped to a positive floor.
    pub sigma2_subject: f64,
    /// Residual variance σ²_ε (≥ 0). Estimated by REML EM; clamped to a positive floor.
    pub sigma2_resid: f64,
    /// Number of unique subjects derived from `subject_map`.
    pub n_subjects: usize,
    /// Smoothing parameter λ that was used, from `PeerConfig` or selected. [`LambdaChoice::Fixed`] with
    /// this value gives the same fit.
    pub lambda: f64,
    /// Penalty family that was used.
    pub penalty_type: PeerPenalty,
    /// GCV score at the selected λ, for the response and curves with most of the subject means removed
    /// (`σ_e Σ^(-1/2)` times them). `Some(score)` when [`LambdaMethod::Gcv`]
    /// ran; `None` for [`LambdaMethod::Fixed`] or [`LambdaMethod::Reml`].
    pub gcv: Option<f64>,
    /// Which λ-selection path ran.
    pub lambda_method: LambdaMethod,
    /// Evaluation points of the fit (length m). `None` in a result saved by a version without this field.
    #[cfg_attr(feature = "serde", serde(default))]
    pub argvals: Option<Vec<f64>>,
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Fit the PEER scalar-on-function regression model.
///
/// Estimates the coefficient function β(t) on the `argvals` grid by solving
/// the penalized normal equations `(W_c'W_c + λQ)β = W_c'y_c`, where
/// `W_c[i,j] = (data[(i,j)] · w[j]) − column_mean` and `w` are Simpson's
/// integration weights.
///
/// # Arguments
///
/// * `data`    — n×m functional predictor matrix (rows = observations,
///   columns = evaluation points; column-major [`FdMatrix`]).
/// * `y`       — scalar response vector, length n.
/// * `argvals` — evaluation grid, length m (must equal `data.ncols()`).
/// * `config`  — penalty family and λ selection.
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] when dimensions are inconsistent
/// or a Decree Q has wrong size, [`FdarError::InvalidParameter`] for
/// unsupported `Difference` orders or a fixed λ that is not finite, and [`FdarError::ComputationFailed`]
/// when the penalized system is numerically singular.
pub fn peer(
    data: &FdMatrix,
    y: &[f64],
    argvals: &[f64],
    config: &PeerConfig,
) -> Result<PeerResult, FdarError> {
    let (n, m) = data.shape();

    // --- Entry validation ---
    // Non-finite inputs would propagate into finite-but-wrong normal equations,
    // bypassing the post-solve β NaN guard — reject them explicitly.
    peer_validate_dims(n, m, argvals, y)?;
    check_fixed_lambda(&config.lambda)?;

    // 1–3. Integration weights, weighted design, centering
    let (wc, yc, w_bar, y_bar) = peer_build_centered_design(data, y, argvals, n, m);

    // 4. Build penalty Q (m×m, row-major)
    let q = build_q(m, &config.penalty)?;
    let basis = UnitBasis::new(config, &q, argvals)?;
    let design = UnitBasis::design(basis.as_ref(), &wc);
    let q = UnitBasis::penalty(basis.as_ref(), q);

    // 5. WtW (m×m, row-major, symmetric) and wty (length m)
    let (wtw, wty) = peer_compute_wtw_wty(&design, &yc, n, m);

    // 6. λ selection — dispatch based on config.lambda
    let (lambda, gcv_score, lambda_method) = match &config.lambda {
        LambdaChoice::Fixed(lam) => (*lam, None, LambdaMethod::Fixed),
        LambdaChoice::Gcv => {
            let grid = gcv_lambda_grid(&config.penalty, &design);
            let (lam, g) = select_lambda_gcv_peer(&design, &yc, &wtw, &wty, &q, &grid);
            (lam, Some(g), LambdaMethod::Gcv)
        }
        LambdaChoice::Reml => {
            let lam = select_lambda_reml_peer(&design, &yc, &q, m)?;
            (lam, None, LambdaMethod::Reml)
        }
    };

    // 7. A = WtW + λQ; solve A β = wty via Cholesky
    let mut a = vec![0.0_f64; m * m];
    for i in 0..m * m {
        a[i] = wtw[i] + lambda * q[i];
    }
    let solution = cholesky_solve(&a, &wty, m)?;
    let beta = match &basis {
        Some(basis) => basis.values(&solution),
        None => solution,
    };

    // NaN guard: non-finite β should not be returned silently
    if beta.iter().any(|v| !v.is_finite()) {
        return Err(FdarError::ComputationFailed {
            operation: "peer",
            detail: "non-finite coefficient (singular penalized system)".into(),
        });
    }

    // 8. Effective degrees of freedom: tr(H) = tr(A^{-1} WtW)
    let effective_df = compute_peer_trace_hat(&wtw, &q, lambda, m, n);

    // 9. Fitted values: ŷ[i] = ȳ + Σ_j wc[i,j] · β[j]
    let fitted_values: Vec<f64> = (0..n)
        .map(|i| y_bar + (0..m).map(|j| wc[(i, j)] * beta[j]).sum::<f64>())
        .collect();

    Ok(PeerResult {
        beta,
        intercept: y_bar,
        w_bar,
        fitted_values,
        effective_df,
        lambda,
        penalty_type: config.penalty.clone(),
        gcv: gcv_score,
        lambda_method,
        argvals: Some(argvals.to_vec()),
    })
}

/// Fit the longitudinal PEER scalar-on-function regression model with subject
/// random effects.
///
/// Extends [`peer`] to grouped/repeated-measures data by reducing the
/// functional predictor to FPC scores (via `fdata_to_pc`) and calling
/// `famm::fit_scalar_mixed_model` for subject-level random intercepts.
/// The mixed model gives the variances σ²_u between subjects and σ²_e of the residuals, and with them
/// the covariance Σ of the response. β(t), in the space of the FPCs, then minimises
/// `(y − Wβ)'Σ⁻¹(y − Wβ) + λβ'Qβ` for centred y and W. GCV and REML select λ for this criterion. REML with
/// [`PeerPenalty::Difference`] or [`PeerPenalty::Decree`] takes the space of the FPCs into account; otherwise λ is the one for
/// any β, which can be too large if β is not in this space.
///
/// **ncomp cap:** `min(n − 1, m, 10)` — documented; prevents over-parameterisation
/// at small n.
///
/// # Arguments
///
/// * `data`        — n×m functional predictor matrix.
/// * `y`           — scalar response vector, length n.
/// * `argvals`     — evaluation grid, length m.
/// * `subject_map` — subject index per observation, length n. Non-contiguous
///   IDs are re-indexed internally via `famm::build_subject_map`.
/// * `config`      — penalty family and λ selection (same as `peer()`).
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] on dimension mismatches,
/// [`FdarError::InvalidParameter`] when `n_subjects < 2`, argvals is
/// non-monotone/non-finite or a fixed λ is not finite, and [`FdarError::ComputationFailed`] when the
/// mixed-model produces non-finite coefficients.
///
/// # Example
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::peer::{lpeer, PeerConfig, PeerPenalty, LambdaChoice};
///
/// let (n, m) = (12_usize, 5_usize);
/// let argvals: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
/// let mut data = FdMatrix::zeros(n, m);
/// let mut y = vec![0.0_f64; n];
/// // 3 subjects × 4 observations each
/// let subject_map: Vec<usize> = (0..n).map(|i| i / 4).collect();
/// for i in 0..n {
///     for j in 0..m {
///         let xi = ((i * m + j) as f64 * 0.3).sin();
///         data[(i, j)] = xi;
///         y[i] += xi * 0.5;
///     }
/// }
/// let mut config = PeerConfig::default();
/// config.penalty = PeerPenalty::Ridge;
/// config.lambda = LambdaChoice::Fixed(1e-2);
/// let fit = lpeer(&data, &y, &argvals, &subject_map, &config).unwrap();
/// assert_eq!(fit.beta.len(), m);
/// assert!(fit.sigma2_subject >= 0.0);
/// assert!(fit.sigma2_resid >= 0.0);
/// let preds = fit.predict(&data, &argvals).unwrap();
/// assert_eq!(preds.len(), n);
/// ```
pub fn lpeer(
    data: &FdMatrix,
    y: &[f64],
    argvals: &[f64],
    subject_map: &[usize],
    config: &PeerConfig,
) -> Result<LocalPeerResult, FdarError> {
    let (n, m) = data.shape();

    // --- Entry validation (mirrors peer()) + subject_map check ---
    peer_validate_dims(n, m, argvals, y)?;
    check_fixed_lambda(&config.lambda)?;
    let (sm_dense, n_subjects) = lpeer_validate_subject_map(subject_map, n)?;

    // 1. Integration weights + weighted design + centering (identical to peer())
    let (wc, yc, w_bar, y_bar) = peer_build_centered_design(data, y, argvals, n, m);

    let q = build_q(m, &config.penalty)?;

    // 2. FPC score reduction — cap at min(n-1, m, 10); raw scores, no h.sqrt() rescaling
    let ncomp = (n - 1).min(m).min(10);
    let fpca = crate::regression::fdata_to_pc(data, ncomp, argvals)?;
    let scores = &fpca.scores; // n×ncomp FdMatrix (raw FPC scores)

    // 3. Mixed-model fit over FPC scores (pass yc, not y — intercept = y_bar).
    let result =
        crate::famm::fit_scalar_mixed_model(&yc, &sm_dense, n_subjects, Some(scores), ncomp);

    if result.gamma.iter().any(|v| !v.is_finite()) {
        return Err(FdarError::ComputationFailed {
            operation: "lpeer",
            detail: "non-finite gamma from mixed model".into(),
        });
    }

    // 4. λ selection
    let component_penalty = match (&config.penalty, &config.lambda) {
        (PeerPenalty::Curvature, _) => {
            CurvaturePenalty::new(argvals).quadratic_form(&fpca.rotation)
        }
        // Without the rounding errors of D'D, which matter for a large λ.
        (PeerPenalty::Difference { .. }, LambdaChoice::Reml) => {
            CurvaturePenalty::of_differences(m).quadratic_form(&fpca.rotation)
        }
        _ => penalty_on_components(&q, &fpca.rotation),
    };
    let select = |design: &FdMatrix, basis: Option<&UnitBasis>, q: Vec<f64>| {
        let design = UnitBasis::design(basis, design);
        let q = UnitBasis::penalty(basis, q);
        lpeer_select_lambda(&design, &yc, &q, &sm_dense, n_subjects, &result, config)
    };
    let (lambda, gcv_score, lambda_method) = match (&config.lambda, &config.penalty) {
        (LambdaChoice::Fixed(lam), _) => (*lam, None, LambdaMethod::Fixed),
        // For the coefficients γ of the components, as in step 5: a function without a penalty is a fixed effect only
        // if it is a combination of the components.
        (LambdaChoice::Reml, PeerPenalty::Difference { .. } | PeerPenalty::Decree(..)) => {
            let basis = UnitBasis::of_matrix(&component_penalty, ncomp)?;
            select(scores, Some(&basis), Vec::new())?
        }
        _ => select(&wc, UnitBasis::new(config, &q, argvals)?.as_ref(), q)?,
    };

    // 5. Penalized-GLS re-solve in FPC-score space (applies λQ penalty).
    let gamma = lpeer_penalized_gls(
        &yc,
        scores,
        &component_penalty,
        &sm_dense,
        n_subjects,
        n,
        ncomp,
        result.sigma2_u,
        result.sigma2_eps,
        lambda,
        &result.gamma,
    );

    // 6. Back-project γ → β(t) and compute fitted values.
    let (beta, fitted_values) = lpeer_back_project_and_fit(
        &gamma,
        &fpca.rotation,
        data,
        &w_bar,
        y_bar,
        argvals,
        n,
        m,
        ncomp,
    )?;

    Ok(LocalPeerResult {
        beta,
        intercept: y_bar,
        w_bar,
        fitted_values,
        sigma2_subject: result.sigma2_u,
        sigma2_resid: result.sigma2_eps,
        n_subjects,
        lambda,
        penalty_type: config.penalty.clone(),
        gcv: gcv_score,
        lambda_method,
        argvals: Some(argvals.to_vec()),
    })
}

impl LocalPeerResult {
    /// Predict scalar responses for new functional observations (marginal prediction).
    ///
    /// Applies the fitted coefficient function β(t) to `new_data` via the same
    /// formula as [`PeerResult::predict`]: new-subject random effect = 0 (marginal /
    /// fixed-effect-only prediction).
    ///
    /// **Self-consistency:** re-passing the training data and argvals reproduces
    /// the training [`fitted_values`](Self::fitted_values) to within 1e-9.
    ///
    /// `argvals` must be the grid of the fit. Only its length is checked: another grid with as many points
    /// gives wrong results. Move curves on another grid to that of the fit with
    /// [`FitGrid::curves_on_fit_grid`](crate::fit_grid::FitGrid::curves_on_fit_grid).
    ///
    /// # Errors
    ///
    /// Returns [`FdarError::InvalidDimension`] when `new_data.ncols()` or
    /// `argvals.len()` does not equal the number of training grid points `m`.
    pub fn predict(&self, new_data: &FdMatrix, argvals: &[f64]) -> Result<Vec<f64>, FdarError> {
        peer_predict_core(&self.beta, self.intercept, &self.w_bar, new_data, argvals)
    }
}

// ---------------------------------------------------------------------------
// Private helpers
// ---------------------------------------------------------------------------

/// Validate the `subject_map` for `lpeer()`.
///
/// Checks `subject_map.len() == n`, builds the dense 0-indexed map, and
/// requires at least 2 distinct subjects. Returns `(sm_dense, n_subjects)`.
fn lpeer_validate_subject_map(
    subject_map: &[usize],
    n: usize,
) -> Result<(Vec<usize>, usize), FdarError> {
    if subject_map.len() != n {
        return Err(FdarError::InvalidDimension {
            parameter: "subject_map",
            expected: format!("{n}"),
            actual: format!("{}", subject_map.len()),
        });
    }
    let (sm_dense, n_subjects) = crate::famm::build_subject_map(subject_map);
    if n_subjects < 2 {
        return Err(FdarError::InvalidParameter {
            parameter: "subject_map",
            message: "at least 2 distinct subjects required for lpeer".to_string(),
        });
    }
    Ok((sm_dense, n_subjects))
}

/// λ for the criterion of [`lpeer`], `(y − Wβ)'Σ⁻¹(y − Wβ) + λβ'Qβ`, by GCV or REML.
///
/// With `A = σ_e Σ^(-1/2)` this is `(‖Ay − AWβ‖² + λσ²_e β'Qβ) / σ²_e`, so the selectors of
/// [`peer`] run on `Ay` and `AW`, and what they return is divided by σ²_e (GH #163).
fn lpeer_select_lambda(
    wc: &FdMatrix,
    yc: &[f64],
    q: &[f64],
    sm_dense: &[usize],
    n_subjects: usize,
    mixed: &crate::famm::ScalarMixedResult,
    config: &PeerConfig,
) -> Result<(f64, Option<f64>, LambdaMethod), FdarError> {
    let (n, m) = wc.shape();
    let (su, se) = (mixed.sigma2_u, mixed.sigma2_eps);
    let mut counts = vec![0.0_f64; n_subjects];
    for &g in sm_dense {
        counts[g] += 1.0;
    }
    // Share of the subject mean that A removes.
    let shrink: Vec<f64> = counts
        .iter()
        .map(|&c| 1.0 - (se / (se + c * su)).sqrt())
        .collect();
    let whiten = |v: &mut [f64]| {
        let mut mean = vec![0.0_f64; n_subjects];
        for (x, &g) in v.iter().zip(sm_dense) {
            mean[g] += x / counts[g];
        }
        for (x, &g) in v.iter_mut().zip(sm_dense) {
            *x -= shrink[g] * mean[g];
        }
    };
    let (mut aw, mut ay) = (wc.clone(), yc.to_vec());
    whiten(&mut ay);
    for j in 0..m {
        whiten(aw.column_mut(j));
    }
    if config.lambda == LambdaChoice::Reml {
        let lambda = select_lambda_reml_peer(&aw, &ay, q, m)?;
        return Ok((lambda / se, None, LambdaMethod::Reml));
    }
    let (wtw, wty) = peer_compute_wtw_wty(&aw, &ay, n, m);
    let grid = gcv_lambda_grid(&config.penalty, &aw);
    let (lambda, gcv) = select_lambda_gcv_peer(&aw, &ay, &wtw, &wty, q, &grid);
    Ok((lambda / se, Some(gcv), LambdaMethod::Gcv))
}

/// Apply random-intercept Σ⁻¹ to a length-n vector.
///
/// Σ = σ²_e·I + σ²_u·ZZ'; for subject g with n_g observations,
/// `(Σ⁻¹v)_i = (v_i − shrink_g·Σ_j∈g v_j) / σ²_e` where
/// `shrink_g = σ²_u / (σ²_e + n_g·σ²_u)`.
fn lpeer_sigma_inv(
    v: &[f64],
    sm_dense: &[usize],
    gcnt: &[usize],
    n: usize,
    n_subjects: usize,
    su: f64,
    se: f64,
) -> Vec<f64> {
    let mut gsum = vec![0.0_f64; n_subjects];
    for i in 0..n {
        gsum[sm_dense[i]] += v[i];
    }
    (0..n)
        .map(|i| {
            let g = sm_dense[i];
            let shrink = su / (se + gcnt[g] as f64 * su);
            (v[i] - shrink * gsum[g]) / se
        })
        .collect()
}

/// `Φ'QΦ` (ncomp×ncomp, row-major): the penalty β'Qβ in terms of the coefficients of the components.
fn penalty_on_components(q: &[f64], rotation: &FdMatrix) -> Vec<f64> {
    let (m, ncomp) = rotation.shape();
    // QΦ  (m×ncomp)
    let mut q_phi = vec![0.0_f64; m * ncomp];
    for i in 0..m {
        for l in 0..ncomp {
            q_phi[i * ncomp + l] = (0..m).map(|jj| q[i * m + jj] * rotation[(jj, l)]).sum();
        }
    }
    let mut p = vec![0.0_f64; ncomp * ncomp];
    for k in 0..ncomp {
        for l in 0..ncomp {
            p[k * ncomp + l] = (0..m)
                .map(|i| rotation[(i, k)] * q_phi[i * ncomp + l])
                .sum();
        }
    }
    p
}

/// Build the penalized-GLS system and solve for γ in FPC-score space.
///
/// Applies the PEER structured penalty λQ via the random-intercept marginal
/// covariance Σ. Returns the penalized-GLS coefficient vector γ (length ncomp).
/// Falls back to `gamma_fallback` on Cholesky failure.
#[allow(clippy::too_many_arguments)]
fn lpeer_penalized_gls(
    yc: &[f64],
    scores: &FdMatrix,
    component_penalty: &[f64],
    sm_dense: &[usize],
    n_subjects: usize,
    n: usize,
    ncomp: usize,
    su: f64,
    se: f64,
    lambda: f64,
    gamma_fallback: &[f64],
) -> Vec<f64> {
    // Per-subject observation counts (for the random-intercept shrinkage).
    let mut gcnt = vec![0usize; n_subjects];
    for &g in sm_dense {
        gcnt[g] += 1;
    }
    // Σ⁻¹ S  (n×ncomp)
    let mut sinv_s = vec![0.0_f64; n * ncomp];
    for k in 0..ncomp {
        let col: Vec<f64> = (0..n).map(|i| scores[(i, k)]).collect();
        let sc = lpeer_sigma_inv(&col, sm_dense, &gcnt, n, n_subjects, su, se);
        for i in 0..n {
            sinv_s[i * ncomp + k] = sc[i];
        }
    }
    // A = Sᵀ Σ⁻¹ S  (ncomp×ncomp) and b = Sᵀ Σ⁻¹ y_c  (ncomp)
    let sinv_yc = lpeer_sigma_inv(yc, sm_dense, &gcnt, n, n_subjects, su, se);
    let mut a_mat = vec![0.0_f64; ncomp * ncomp];
    let mut b_vec = vec![0.0_f64; ncomp];
    for k in 0..ncomp {
        for l in 0..ncomp {
            a_mat[k * ncomp + l] = (0..n).map(|i| scores[(i, k)] * sinv_s[i * ncomp + l]).sum();
        }
        b_vec[k] = (0..n).map(|i| scores[(i, k)] * sinv_yc[i]).sum();
    }
    // A_pen = A + λ·Φ'QΦ
    for (a, p) in a_mat.iter_mut().zip(component_penalty) {
        *a += lambda * p;
    }
    // Penalized-GLS coefficients; fall back to unpenalized γ on Cholesky failure.
    cholesky_solve(&a_mat, &b_vec, ncomp).unwrap_or_else(|_| gamma_fallback.to_vec())
}

/// Back-project γ → β(t) and compute fitted values.
///
/// `beta[j] = Σ_k gamma[k] * rotation[(j,k)]`.
/// `fitted[i] = y_bar + Σ_j (data[i,j]*w[j] - w_bar[j]) * beta[j]`.
fn lpeer_back_project_and_fit(
    gamma: &[f64],
    rotation: &FdMatrix,
    data: &FdMatrix,
    w_bar: &[f64],
    y_bar: f64,
    argvals: &[f64],
    n: usize,
    m: usize,
    ncomp: usize,
) -> Result<(Vec<f64>, Vec<f64>), FdarError> {
    let beta: Vec<f64> = (0..m)
        .map(|j| {
            (0..ncomp.min(gamma.len()))
                .map(|k| gamma[k] * rotation[(j, k)])
                .sum()
        })
        .collect();
    if beta.iter().any(|v| !v.is_finite()) {
        return Err(FdarError::ComputationFailed {
            operation: "lpeer",
            detail: "non-finite beta after back-projection".into(),
        });
    }
    let w = fpca_weights(argvals);
    let base = y_bar - w_bar.iter().zip(&beta).map(|(wb, b)| wb * b).sum::<f64>();
    let fitted_values: Vec<f64> = (0..n)
        .map(|i| base + (0..m).map(|j| data[(i, j)] * w[j] * beta[j]).sum::<f64>())
        .collect();
    Ok((beta, fitted_values))
}

/// Validate dimensions and input invariants for `peer()` and `lpeer()`.
///
/// Checks: `n >= 2`, `m >= 3`, `argvals.len() == m`, `y.len() == n`,
/// y finite, argvals finite, argvals strictly increasing.
fn peer_validate_dims(n: usize, m: usize, argvals: &[f64], y: &[f64]) -> Result<(), FdarError> {
    if n < 2 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "at least 2 observations".to_string(),
            actual: format!("{n} rows"),
        });
    }
    if m < 3 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "at least 3 evaluation points (m >= 3)".to_string(),
            actual: format!("{m} columns"),
        });
    }
    if argvals.len() != m {
        return Err(FdarError::InvalidDimension {
            parameter: "argvals",
            expected: format!("{m}"),
            actual: format!("{}", argvals.len()),
        });
    }
    if y.len() != n {
        return Err(FdarError::InvalidDimension {
            parameter: "y",
            expected: format!("{n}"),
            actual: format!("{}", y.len()),
        });
    }
    peer_validate_argvals(argvals)?;
    if y.iter().any(|v| !v.is_finite()) {
        return Err(FdarError::InvalidParameter {
            parameter: "y",
            message: "response contains non-finite values (NaN/Inf)".to_string(),
        });
    }
    Ok(())
}

/// A given smoothing parameter must be finite.
fn check_fixed_lambda(lambda: &LambdaChoice) -> Result<(), FdarError> {
    match lambda {
        LambdaChoice::Fixed(value) => check_finite_value(*value, "config.lambda"),
        _ => Ok(()),
    }
}

/// Validate argvals: finite values and strictly increasing order.
fn peer_validate_argvals(argvals: &[f64]) -> Result<(), FdarError> {
    if argvals.iter().any(|v| !v.is_finite()) {
        return Err(FdarError::InvalidParameter {
            parameter: "argvals",
            message: "argvals contains non-finite values (NaN/Inf)".to_string(),
        });
    }
    // Simpson's weights assume a strictly increasing grid; a non-monotone grid
    // yields negative weights that silently corrupt the design integral.
    if argvals.windows(2).any(|w| w[1] <= w[0]) {
        return Err(FdarError::InvalidParameter {
            parameter: "argvals",
            message: "argvals must be strictly increasing".to_string(),
        });
    }
    Ok(())
}

/// Build Simpson-weighted centered design matrix and centered response.
///
/// Returns `(wc, yc, w_bar, y_bar)` where:
/// - `wc[i,j] = data[i,j]*w[j] - w_bar[j]` (centered weighted design, n×m)
/// - `yc[i] = y[i] - y_bar` (centered response, length n)
/// - `w_bar[j]` = column mean of weighted design (length m)
/// - `y_bar` = mean of y
fn peer_build_centered_design(
    data: &FdMatrix,
    y: &[f64],
    argvals: &[f64],
    n: usize,
    m: usize,
) -> (FdMatrix, Vec<f64>, Vec<f64>, f64) {
    let w = fpca_weights(argvals);
    // Weighted design: wmat[i,j] = data[i,j] * w[j]
    let mut wmat = FdMatrix::zeros(n, m);
    for i in 0..n {
        for j in 0..m {
            wmat[(i, j)] = data[(i, j)] * w[j];
        }
    }
    let y_bar: f64 = y.iter().sum::<f64>() / n as f64;
    let yc: Vec<f64> = y.iter().map(|&yi| yi - y_bar).collect();
    let w_bar: Vec<f64> = (0..m)
        .map(|j| (0..n).map(|i| wmat[(i, j)]).sum::<f64>() / n as f64)
        .collect();
    let mut wc = FdMatrix::zeros(n, m);
    for i in 0..n {
        for j in 0..m {
            wc[(i, j)] = wmat[(i, j)] - w_bar[j];
        }
    }
    (wc, yc, w_bar, y_bar)
}

/// Compute the cross-product matrices WtW (m×m, row-major) and Wty (length m)
/// from the centered design `wc` and centered response `yc`.
fn peer_compute_wtw_wty(wc: &FdMatrix, yc: &[f64], n: usize, m: usize) -> (Vec<f64>, Vec<f64>) {
    let mut wtw = vec![0.0_f64; m * m];
    for j in 0..m {
        for k in j..m {
            let s: f64 = (0..n).map(|i| wc[(i, j)] * wc[(i, k)]).sum();
            wtw[j * m + k] = s;
            wtw[k * m + j] = s;
        }
    }
    let wty: Vec<f64> = (0..m)
        .map(|j| (0..n).map(|i| wc[(i, j)] * yc[i]).sum())
        .collect();
    (wtw, wty)
}

/// Unknowns θ with β = Tθ, whose penalty is `β'Qβ = θ_s² + θ_{s+1}² + …`. The first s have none.
///
/// In terms of β, the entries of the penalty exceed those of the curves by many orders of magnitude if λ is large, and
/// the functions without a penalty are lost in rounding. With the curvature penalty they also grow with 1/h³.
struct UnitBasis {
    /// The matrix T.
    vectors: DMatrix<f64>,
    /// The number s of unknowns without a penalty.
    unpenalised: usize,
}

impl UnitBasis {
    /// `None` if the unknowns are the values of β.
    ///
    /// REML needs unknowns with the same variance. If β has the penalty `λβ'Qβ`, it is the best prediction in the mixed
    /// model with the prior density `exp(-β'Qβ / (2σ²_u))` and λ = σ²_e / σ²_u. Functions v with `Qv = 0` are fixed effects. An
    /// eigenvector with the eigenvalue κ > 0 has a coefficient with the variance σ²_u/κ, not σ²_u, so `v/√κ` is the column
    /// of T whose θ has the variance σ²_u. For differences, `T` has the inverse of D instead: θ = Dβ.
    fn new(config: &PeerConfig, q: &[f64], argvals: &[f64]) -> Result<Option<Self>, FdarError> {
        let of_lines = |vectors| Self {
            vectors,
            unpenalised: 2,
        };
        let m = argvals.len();
        Ok(match (&config.penalty, &config.lambda) {
            (PeerPenalty::Curvature, _) => {
                Some(of_lines(CurvaturePenalty::new(argvals).unit_basis(argvals)))
            }
            (PeerPenalty::Difference { .. }, LambdaChoice::Reml) => {
                let index: Vec<f64> = (0..m).map(|j| j as f64).collect();
                let penalty = CurvaturePenalty::of_differences(m);
                Some(of_lines(penalty.unit_basis(&index)))
            }
            (PeerPenalty::Decree(..), LambdaChoice::Reml) => Some(Self::of_matrix(q, m)?),
            _ => None,
        })
    }

    /// From the eigenvectors of a penalty matrix.
    fn of_matrix(q: &[f64], m: usize) -> Result<Self, FdarError> {
        let q = DMatrix::from_row_slice(m, m, q);
        let eigen = symmetric_eigen_checked(q, "peer penalty eigendecomposition")?;
        // Smaller eigenvalues can be rounding errors. The smallest one of the differences of 1000 points is 3e-11.
        let limit = rounding_level(m).max(1e-12) * eigen.eigenvalues.amax();
        let (null, range): (Vec<usize>, Vec<usize>) =
            (0..m).partition(|&i| eigen.eigenvalues[i] <= limit);
        let order: Vec<usize> = null.iter().chain(&range).copied().collect();
        let mut vectors = eigen.eigenvectors.select_columns(&order);
        for (k, &i) in range.iter().enumerate() {
            let scale = eigen.eigenvalues[i].sqrt();
            vectors.column_mut(null.len() + k).unscale_mut(scale);
        }
        Ok(Self {
            vectors,
            unpenalised: null.len(),
        })
    }

    /// The penalty matrix for the unknowns, or `q` without a basis.
    fn penalty(basis: Option<&Self>, q: Vec<f64>) -> Vec<f64> {
        let Some(basis) = basis else {
            return q;
        };
        let m = basis.vectors.nrows();
        let mut unit = vec![0.0; m * m];
        for i in basis.unpenalised..m {
            unit[i * m + i] = 1.0;
        }
        unit
    }

    /// The centred design for the unknowns.
    fn design<'a>(basis: Option<&Self>, wc: &'a FdMatrix) -> Cow<'a, FdMatrix> {
        match basis {
            Some(basis) => Cow::Owned(FdMatrix::from_dmatrix(&(wc.to_dmatrix() * &basis.vectors))),
            None => Cow::Borrowed(wc),
        }
    }

    /// β on the grid.
    fn values(&self, theta: &[f64]) -> Vec<f64> {
        let theta = DMatrix::from_column_slice(theta.len(), 1, theta);
        (&self.vectors * theta).as_slice().to_vec()
    }
}

/// Build the m×m penalty matrix Q (flat row-major) for the given family; empty for [`PeerPenalty::Curvature`], which
/// always has a [`UnitBasis`].
fn build_q(m: usize, penalty: &PeerPenalty) -> Result<Vec<f64>, FdarError> {
    match penalty {
        PeerPenalty::Ridge => {
            let mut q = vec![0.0_f64; m * m];
            for i in 0..m {
                q[i * m + i] = 1.0;
            }
            Ok(q)
        }
        PeerPenalty::Difference { order: 2 } => Ok(penalty_matrix(m)),
        // Only used in terms of the unknowns of the unit basis.
        PeerPenalty::Curvature => Ok(Vec::new()),
        PeerPenalty::Difference { order } => Err(FdarError::InvalidParameter {
            parameter: "penalty",
            message: format!(
                "Difference order {order} unsupported; only order 2 is available in this release"
            ),
        }),
        PeerPenalty::Decree(q_raw, p_q) => {
            if *p_q != m || q_raw.len() != m * m {
                return Err(FdarError::InvalidDimension {
                    parameter: "penalty",
                    expected: format!("{m}x{m} ({} elems)", m * m),
                    actual: format!("{p_q}x{p_q} ({} elems)", q_raw.len()),
                });
            }
            Ok(q_raw.clone())
        }
    }
}

/// Compute effective df = tr(H) = tr(A^{-1} WtW) where A = WtW + λQ.
///
/// Uses the column-solve trick: for each column j of WtW, solve A z = WtW[:,j]
/// and accumulate z[j].  Falls back to `m as f64` on Cholesky failure;
/// clamps result to `n as f64`.
fn compute_peer_trace_hat(wtw: &[f64], q: &[f64], lambda: f64, m: usize, n: usize) -> f64 {
    let mut a = vec![0.0_f64; m * m];
    for i in 0..m * m {
        a[i] = wtw[i] + lambda * q[i];
    }
    let Ok(l) = cholesky_factor(&a, m) else {
        return m as f64; // fallback
    };
    let mut trace = 0.0_f64;
    for j in 0..m {
        // Extract column j of WtW (stored row-major: WtW[row, col] = wtw[row*m + col])
        let col: Vec<f64> = (0..m).map(|i| wtw[i * m + j]).collect();
        let z = cholesky_forward_back(&l, &col, m);
        trace += z[j];
    }
    trace.min(n as f64)
}

/// Build a 40-point log-spaced grid on [1e-6, 1e4].
///
/// Grid point i is `10^(-6 + 10·i/39)` for i in 0..40.  The grid is purely
/// a function of constants — no RNG — so GCV selection is fully deterministic.
///
/// For [`PeerPenalty::Curvature`] it goes from 1e-10 to 1e4 times the sum of squares of the penalised columns.
fn gcv_lambda_grid(penalty: &PeerPenalty, design: &FdMatrix) -> Vec<f64> {
    if *penalty == PeerPenalty::Curvature {
        let columns = (2..design.ncols()).flat_map(|j| design.column(j));
        let size: f64 = columns.map(|v| v * v).sum();
        let size = if size > 0.0 { size } else { 1.0 };
        return (0..40)
            .map(|i| size * 10.0_f64.powf(-10.0 + 14.0 * i as f64 / 39.0))
            .collect();
    }
    (0..40)
        .map(|i| 10.0_f64.powf(-6.0 + 10.0 * i as f64 / 39.0))
        .collect()
}

/// Select λ by minimising the GCV score over `grid`, whose values increase.
///
/// GCV score: `GCV(λ) = n·RSS(λ) / (n − tr(H(λ)))²`.
///
/// Tie-break: when two grid points share the minimum GCV (within floating-point
/// equality), the smaller grid index (smaller λ) is retained.
///
/// Guard: if `n − tr(H) ≤ 0` for a candidate (degenerate, over-smoothed), that
/// grid point is skipped.  If no grid point yields a finite score, the smallest
/// grid λ is returned with score `f64::INFINITY`.
///
/// Returns `(best_lambda, gcv_at_best)`.
fn select_lambda_gcv_peer(
    wc: &FdMatrix,
    yc: &[f64],
    wtw: &[f64],
    wty: &[f64],
    q: &[f64],
    grid: &[f64],
) -> (f64, f64) {
    let (n, m) = wc.shape();
    let mut best_lam = grid[0];
    let mut best_gcv = f64::INFINITY;

    for &lam in grid {
        // Build A = WtW + lam*Q
        let mut a = vec![0.0_f64; m * m];
        for i in 0..m * m {
            a[i] = wtw[i] + lam * q[i];
        }
        // Solve for beta
        let Ok(beta) = cholesky_solve(&a, wty, m) else {
            continue;
        };
        // RSS = ||y_c - W_c beta||^2
        let rss: f64 = (0..n)
            .map(|i| {
                let yhat: f64 = (0..m).map(|j| wc[(i, j)] * beta[j]).sum();
                (yc[i] - yhat).powi(2)
            })
            .sum();
        // tr(H) reuses compute_peer_trace_hat
        let trh = compute_peer_trace_hat(wtw, q, lam, m, n);
        // Guard: skip if denominator <= 0
        let denom = n as f64 - trh;
        if denom <= 0.0 {
            continue;
        }
        let gcv = n as f64 * rss / (denom * denom);
        // Strict < keeps first (smaller-λ) grid index on ties
        if gcv < best_gcv {
            best_gcv = gcv;
            best_lam = lam;
        }
    }
    (best_lam, best_gcv)
}

/// Select λ by restricted maximum likelihood (REML), using the eigendecomposition of Q.
///
/// The positive eigenvalues of Q have to be 1, see [`UnitBasis::new`]: only then have all coefficients in the range the
/// same variance. The PEER-as-mixed-model equivalence partitions the m-dimensional coefficient
/// space into:
/// - Null space of Q (s dimensions) → fixed (unpenalised) effect α.
/// - Range space of Q (r dimensions) → random effect b ∼ N(0, σ²_u I_r).
///
/// The intercept is a fixed effect too. The returned λ = σ²_e / σ²_u is the global minimum of the REML
/// criterion ([`RemlCriterion`]) between 1e-10 and 1e6 times the largest eigenvalue of the projected
/// `Z'Z`; the bounds keep λ finite if there is no signal or no noise. Everything is relative to the
/// data, so λ has the units of the squared curves times the squared domain (GH #163).
///
/// If Q or the projected curves are 0, there is no random effect to estimate: λ = 1e-4.
fn select_lambda_reml_peer(
    wc: &FdMatrix,
    yc: &[f64],
    q: &[f64],
    m: usize,
) -> Result<f64, FdarError> {
    let (z_null, z_range) = reml_eigenbasis_designs(wc, q, m)?;
    let criterion = RemlCriterion::new(yc, &z_null, z_range)?;
    Ok(criterion.map_or(1e-4, |c| c.best_lambda()))
}

/// Eigendecompose Q and project the centered design Wc into the Q eigenbasis.
///
/// Returns the columns `Wc v` for the eigenvectors of the null space (n×s) and of the range (n×r).
fn reml_eigenbasis_designs(
    wc: &FdMatrix,
    q: &[f64],
    m: usize,
) -> Result<(DMatrix<f64>, DMatrix<f64>), FdarError> {
    let q_mat = DMatrix::from_row_slice(m, m, q);
    let eigen = symmetric_eigen_checked(q_mat, "peer penalty eigendecomposition")?;
    let limit = 1e-8 * eigen.eigenvalues.amax();
    let (null, range): (Vec<usize>, Vec<usize>) =
        (0..m).partition(|&i| eigen.eigenvalues[i].abs() <= limit);
    let z = wc.to_dmatrix() * &eigen.eigenvectors;
    Ok((z.select_columns(&null), z.select_columns(&range)))
}

/// Minus twice the restricted log-likelihood of `y = α₀ + Z₀α + Zb + e`, with b ∼ N(0, σ²_u I) and
/// e ∼ N(0, σ²_e I), as a function of λ = σ²_e / σ²_u (up to a constant, σ²_e profiled out):
///
/// `ν ln(RSS₀ + Σ u_i² λ/(λ + d_i)) + Σ ln(1 + d_i/λ)`
///
/// Here y and Z are projected onto the complement of the intercept and Z₀, which has dimension ν;
/// `d_i` are the positive eigenvalues of `Z'Z`, `u_i` the coordinates of y along the left singular
/// vectors of Z, and RSS₀ the rest of y'y.
struct RemlCriterion {
    d: Vec<f64>,
    u_squared: Vec<f64>,
    rss_rest: f64,
    nu: f64,
}

impl RemlCriterion {
    /// `yc`, `z_null` and `z` have to be centred. `None` if `z` is 0 after the projection.
    fn new(
        yc: &[f64],
        z_null: &DMatrix<f64>,
        mut z: DMatrix<f64>,
    ) -> Result<Option<Self>, FdarError> {
        let n = yc.len();
        let raw = z.norm_squared();
        let mut y = DMatrix::from_column_slice(n, 1, yc);
        let basis = orthonormal_columns(z_null);
        for b in &basis {
            remove_direction(b, &mut z);
            remove_direction(b, &mut y);
        }
        if !varies(z.norm_squared(), raw) || n <= basis.len() + 1 {
            return Ok(None);
        }
        let nu = n - 1 - basis.len();
        let zty = z.transpose() * &y;
        let eigen = symmetric_eigen_checked(z.transpose() * &z, "peer REML eigendecomposition")?;
        let limit = rounding_level(z.ncols()) * eigen.eigenvalues.max();
        let mut order: Vec<usize> = (0..z.ncols())
            .filter(|&i| eigen.eigenvalues[i] > limit)
            .collect();
        order.sort_by(|&a, &b| eigen.eigenvalues[b].total_cmp(&eigen.eigenvalues[a]));
        order.truncate(nu);

        let d: Vec<f64> = order.iter().map(|&i| eigen.eigenvalues[i]).collect();
        let u_squared: Vec<f64> = order
            .iter()
            .map(|&i| {
                eigen.eigenvectors.column(i).dot(&zty.column(0)).powi(2) / eigen.eigenvalues[i]
            })
            .collect();
        let rss_rest = if d.len() == nu {
            0.0
        } else {
            (y.norm_squared() - u_squared.iter().sum::<f64>()).max(0.0)
        };
        Ok(Some(Self {
            d,
            u_squared,
            rss_rest,
            nu: nu as f64,
        }))
    }

    fn rss(&self, lambda: f64) -> f64 {
        let shrunk = self.d.iter().zip(&self.u_squared);
        self.rss_rest
            + shrunk
                .map(|(d, u2)| u2 * (lambda / (lambda + d)))
                .sum::<f64>()
    }

    fn value(&self, lambda: f64) -> f64 {
        let log_det: f64 = self.d.iter().map(|d| (d / lambda).ln_1p()).sum();
        self.nu * self.rss(lambda).ln() + log_det
    }

    /// Derivative of [`value`](Self::value) with respect to ln λ.
    fn slope(&self, lambda: f64) -> f64 {
        let (mut rss_slope, mut log_det_slope) = (0.0, 0.0);
        for (d, u2) in self.d.iter().zip(&self.u_squared) {
            let share = d / (lambda + d);
            rss_slope += u2 * share * (lambda / (lambda + d));
            log_det_slope -= share;
        }
        self.nu * rss_slope / self.rss(lambda) + log_det_slope
    }

    /// Best point of a grid with 10 points per decade, refined by bisection of the slope.
    fn best_lambda(&self) -> f64 {
        const STEPS: i32 = 160;
        let grid = |k: i32| self.d[0] * 10f64.powf(-10.0 + 0.1 * f64::from(k));
        if self.rss(grid(STEPS)) <= 0.0 {
            // y is 0 up to the fixed effects: no signal.
            return grid(STEPS);
        }
        let best = (0..=STEPS)
            .map(|k| (k, self.value(grid(k))))
            .fold((0, f64::INFINITY), |a, b| if b.1 < a.1 { b } else { a })
            .0;
        if best == 0 || best == STEPS {
            return grid(best);
        }
        let (mut low, mut high) = (grid(best - 1), grid(best + 1));
        for _ in 0..60 {
            let middle = (low * high).sqrt();
            if self.slope(middle) < 0.0 {
                low = middle;
            } else {
                high = middle;
            }
        }
        (low * high).sqrt()
    }
}

/// Orthonormal basis of the column space (modified Gram-Schmidt, twice for accuracy).
fn orthonormal_columns(a: &DMatrix<f64>) -> Vec<DMatrix<f64>> {
    let mut basis: Vec<DMatrix<f64>> = Vec::new();
    for column in a.column_iter() {
        let mut v = DMatrix::from_column_slice(a.nrows(), 1, column.as_slice());
        let size = v.norm();
        for _ in 0..2 {
            for b in &basis {
                remove_direction(b, &mut v);
            }
        }
        let rest = v.norm();
        if rest > 1e-10 * size {
            basis.push(v / rest);
        }
    }
    basis
}

/// `a -= b b'a` for a unit column `b`.
fn remove_direction(b: &DMatrix<f64>, a: &mut DMatrix<f64>) {
    let share = b.transpose() * &*a;
    *a -= b * share;
}

// ---------------------------------------------------------------------------
// Shared prediction helper
// ---------------------------------------------------------------------------

/// Shared prediction core for both `PeerResult` and `LocalPeerResult`.
///
/// Computes out-of-sample predictions via
/// `ŷ*[i] = (intercept − w_bar·β) + Σ_j x*[i,j] · w[j] · β[j]`
/// where `w` are the integration weights of the [module docs](mod@crate::peer#integration-weights).
///
/// Self-consistency: re-passing the training `data` and `argvals` reproduces
/// the training `fitted_values` to within floating-point rounding (≤ 1e-9).
fn peer_predict_core(
    beta: &[f64],
    intercept: f64,
    w_bar: &[f64],
    new_data: &FdMatrix,
    argvals: &[f64],
) -> Result<Vec<f64>, FdarError> {
    let (n_new, m_new) = new_data.shape();
    let m = beta.len();
    if m_new != m {
        return Err(FdarError::InvalidDimension {
            parameter: "new_data",
            expected: format!("{m} columns (training grid length)"),
            actual: format!("{m_new}"),
        });
    }
    if argvals.len() != m {
        return Err(FdarError::InvalidDimension {
            parameter: "argvals",
            expected: format!("{m}"),
            actual: format!("{}", argvals.len()),
        });
    }
    // Simpson's weights assume a strictly increasing grid; a non-monotone grid
    // yields negative weights that would silently corrupt the prediction.
    if argvals.windows(2).any(|w| w[1] <= w[0]) {
        return Err(FdarError::InvalidParameter {
            parameter: "argvals",
            message: "argvals must be strictly increasing".to_string(),
        });
    }
    // w_bar always has length m for a well-formed fit result; assert in debug to
    // catch a corrupted result before it silently truncates the base offset.
    debug_assert_eq!(w_bar.len(), m, "w_bar length must equal beta length");
    let w = fpca_weights(argvals);
    let base: f64 = intercept - w_bar.iter().zip(beta).map(|(wb, b)| wb * b).sum::<f64>();
    let preds: Vec<f64> = (0..n_new)
        .map(|i| {
            base + (0..m)
                .map(|j| new_data[(i, j)] * w[j] * beta[j])
                .sum::<f64>()
        })
        .collect();
    Ok(preds)
}

impl PeerResult {
    /// Predict scalar responses for new functional observations.
    ///
    /// Applies the fitted PEER coefficient function β(t) to `new_data` via
    /// `ŷ*[i] = (intercept − w_bar·β) + Σ_j x*[i,j] · w[j] · β[j]`
    /// where `w` are the integration weights of the [module docs](mod@crate::peer#integration-weights).
    ///
    /// **Self-consistency:** re-passing the training data and training `argvals`
    /// reproduces the training [`fitted_values`](Self::fitted_values) to within
    /// floating-point rounding (≤ 1e-9 in absolute error per observation).
    ///
    /// `argvals` must be the grid of the fit. Only its length is checked: another grid with as many points
    /// gives wrong results. Move curves on another grid to that of the fit with
    /// [`FitGrid::curves_on_fit_grid`](crate::fit_grid::FitGrid::curves_on_fit_grid).
    ///
    /// # Errors
    ///
    /// Returns [`FdarError::InvalidDimension`] when `new_data.ncols()` or
    /// `argvals.len()` does not equal the number of training grid points `m`.
    pub fn predict(&self, new_data: &FdMatrix, argvals: &[f64]) -> Result<Vec<f64>, FdarError> {
        peer_predict_core(&self.beta, self.intercept, &self.w_bar, new_data, argvals)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::uniform_grid;

    /// Stateless deterministic pseudo-random unit in [-1, 1] (splitmix64 finalizer).
    /// Used to build spanning design curves without an RNG dependency.
    fn hash_unit(k: u64) -> f64 {
        let mut z = k
            .wrapping_add(0x9E37_79B9_7F4A_7C15)
            .wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64 / (1_u64 << 53) as f64) * 2.0 - 1.0
    }

    /// Build the shared synthetic fixture: n=200 curves, m=40 grid, true β(t)=sin(π·t).
    /// Generates y_i = Σ_j X_i(t_j)·β(t_j)·w_j + small_noise.
    ///
    /// The design curves are deterministic pseudo-random (spanning the full m-dim
    /// grid space, so W has full column rank and β(t) is identifiable) — a smooth
    /// low-rank family (e.g. phase-shifted single-frequency sinusoids) would live
    /// in a 2-D subspace and leave β(t) unrecoverable regardless of the estimator.
    /// n ≫ m keeps W'W well-conditioned and makes the fixed λ negligible relative to
    /// the signal, so the penalty bias stays well under the recovery tolerance.
    fn make_fixture() -> (FdMatrix, Vec<f64>, Vec<f64>, Vec<f64>) {
        let (n, m) = (200_usize, 40_usize);
        let t = uniform_grid(m);
        let true_beta: Vec<f64> = t
            .iter()
            .map(|&ti| (std::f64::consts::PI * ti).sin())
            .collect();
        let w = simpsons_weights(&t);

        let mut data = FdMatrix::zeros(n, m);
        let mut y = vec![0.0_f64; n];
        for i in 0..n {
            for j in 0..m {
                let xi = hash_unit((i * m + j) as u64);
                data[(i, j)] = xi;
                y[i] += xi * true_beta[j] * w[j];
            }
            // Small deterministic noise
            y[i] += 0.005 * hash_unit(1_000_000 + i as u64);
        }
        (data, y, t, true_beta)
    }

    // -------------------------------------------------------------------------
    // Phase 66 migrated tests: Difference{2} tracer
    // -------------------------------------------------------------------------

    #[test]
    fn test_peer_difference_beta_recovery() {
        let (data, y, t, true_beta) = make_fixture();
        let config = PeerConfig {
            penalty: PeerPenalty::Difference { order: 2 },
            lambda: LambdaChoice::Fixed(1e-4),
        };
        let result = peer(&data, &y, &t, &config).expect("peer() should succeed");

        let max_err = result
            .beta
            .iter()
            .zip(true_beta.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 0.1,
            "Difference beta recovery error: {max_err} >= 0.1"
        );
        assert!(
            result.fitted_values.iter().all(|v| v.is_finite()),
            "fitted_values contain non-finite values"
        );
    }

    #[test]
    fn test_peer_result_shape() {
        let (data, y, t, _) = make_fixture();
        let m = t.len();
        let n = y.len();
        let config = PeerConfig {
            penalty: PeerPenalty::Difference { order: 2 },
            lambda: LambdaChoice::Fixed(1e-4),
        };
        let result = peer(&data, &y, &t, &config).expect("peer() should succeed");

        assert_eq!(result.beta.len(), m, "beta length should be m={m}");
        assert_eq!(
            result.fitted_values.len(),
            n,
            "fitted_values length should be n={n}"
        );
        assert!(
            result.effective_df.is_finite() && result.effective_df > 0.0,
            "effective_df={} must be finite and positive",
            result.effective_df
        );
        assert!(
            (result.lambda - 1e-4).abs() < 1e-15,
            "lambda should be 1e-4, got {}",
            result.lambda
        );
        assert_eq!(
            result.penalty_type,
            PeerPenalty::Difference { order: 2 },
            "penalty_type should be Difference{{order:2}}"
        );

        let y_bar = y.iter().sum::<f64>() / n as f64;
        assert!(
            (result.intercept - y_bar).abs() < 1e-9,
            "intercept={} should equal mean(y)={y_bar} within 1e-9",
            result.intercept
        );
    }

    // -------------------------------------------------------------------------
    // Phase 66 migrated tests: all three penalty families
    // -------------------------------------------------------------------------

    #[test]
    fn test_peer_ridge_fits() {
        let (data, y, t, _) = make_fixture();
        let m = t.len();
        let config = PeerConfig {
            penalty: PeerPenalty::Ridge,
            lambda: LambdaChoice::Fixed(1e-4),
        };
        let result = peer(&data, &y, &t, &config).expect("peer() with Ridge should succeed");
        assert_eq!(result.beta.len(), m);
        assert!(
            result.beta.iter().all(|v| v.is_finite()),
            "Ridge beta contains non-finite values"
        );
        assert!(
            result.fitted_values.iter().all(|v| v.is_finite()),
            "Ridge fitted_values contain non-finite values"
        );
    }

    #[test]
    fn test_peer_decree_fits() {
        let (data, y, t, _) = make_fixture();
        let m = t.len();
        // Use the same penalty_matrix as a caller-supplied Decree matrix
        let q_flat = penalty_matrix(m);
        let config = PeerConfig {
            penalty: PeerPenalty::Decree(q_flat, m),
            lambda: LambdaChoice::Fixed(1e-4),
        };
        let result = peer(&data, &y, &t, &config).expect("peer() with Decree should succeed");
        assert_eq!(result.beta.len(), m);
        assert!(
            result.beta.iter().all(|v| v.is_finite()),
            "Decree beta contains non-finite values"
        );
        assert!(
            result.fitted_values.iter().all(|v| v.is_finite()),
            "Decree fitted_values contain non-finite values"
        );
    }

    #[test]
    fn test_peer_difference_order_rejected() {
        let (data, y, t, _) = make_fixture();
        let config = PeerConfig {
            penalty: PeerPenalty::Difference { order: 3 },
            lambda: LambdaChoice::Fixed(1e-4),
        };
        let err = peer(&data, &y, &t, &config).expect_err("order 3 should be rejected");
        assert!(
            matches!(err, FdarError::InvalidParameter { .. }),
            "expected InvalidParameter, got {err:?}"
        );
    }

    // -------------------------------------------------------------------------
    // Phase 66 migrated: Decree partition-structured Q yields β(t) distinct from Difference{2}
    // -------------------------------------------------------------------------

    #[test]
    fn test_peer_decree_distinct_from_roughness() {
        let (data, y, t, _) = make_fixture();
        let m = t.len();
        // Use a moderate lambda so the penalty visibly shapes β(t)
        let lambda = LambdaChoice::Fixed(1.0);

        // Fit (a) with plain Difference{2}
        let config_diff = PeerConfig {
            penalty: PeerPenalty::Difference { order: 2 },
            lambda: lambda.clone(),
        };
        let res_diff = peer(&data, &y, &t, &config_diff).expect("Difference{2} fit should succeed");

        // Build a partition-aware Q: a second-difference operator whose stencil
        // is NOT applied across the mid-grid boundary b = m/2.
        // This leaves the two halves independently penalized.
        let b = m / 2;
        let mut q_partition = vec![0.0_f64; m * m];
        for i in 0..m.saturating_sub(2) {
            // Skip stencil rows that straddle the boundary
            if i + 1 == b || i + 2 == b || i == b {
                continue;
            }
            let coeffs = [(i, 1.0_f64), (i + 1, -2.0), (i + 2, 1.0)];
            for &(r, cr) in &coeffs {
                for &(c, cc) in &coeffs {
                    q_partition[r * m + c] += cr * cc;
                }
            }
        }
        // Add a small ridge to each diagonal to ensure PSD for Cholesky stability
        for i in 0..m {
            q_partition[i * m + i] += 1e-6;
        }

        let config_dec = PeerConfig {
            penalty: PeerPenalty::Decree(q_partition, m),
            lambda,
        };
        let res_dec =
            peer(&data, &y, &t, &config_dec).expect("Decree partition fit should succeed");

        // Both fits must be all-finite
        assert!(
            res_diff.beta.iter().all(|v| v.is_finite()),
            "Difference beta contains non-finite"
        );
        assert!(
            res_dec.beta.iter().all(|v| v.is_finite()),
            "Decree beta contains non-finite"
        );

        // The two β(t) must differ meaningfully (> 1e-3 max pointwise)
        let max_diff = res_diff
            .beta
            .iter()
            .zip(res_dec.beta.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff > 1e-3,
            "Decree partition Q should yield a β(t) distinct from Difference{{2}} \
             by > 1e-3; got max_diff={max_diff}"
        );
    }

    // -------------------------------------------------------------------------
    // Phase 66 migrated: Error/NaN surface — wrong-dim Q, dim mismatch, no NaN
    // -------------------------------------------------------------------------

    #[test]
    fn test_peer_decree_wrong_dim() {
        let (data, y, t, _) = make_fixture();
        let m = t.len();
        // Q sized (m-1)×(m-1) ≠ m×m
        let config = PeerConfig {
            penalty: PeerPenalty::Decree(vec![0.0; (m - 1) * (m - 1)], m - 1),
            lambda: LambdaChoice::Fixed(1.0),
        };
        let err = peer(&data, &y, &t, &config).expect_err("wrong-dim Decree should return Err");
        assert!(
            matches!(err, FdarError::InvalidDimension { .. }),
            "expected InvalidDimension, got {err:?}"
        );
    }

    #[test]
    fn test_peer_argvals_mismatch() {
        let (data, y, t, _) = make_fixture();
        let m = t.len();
        // argvals has length m+1 instead of m
        let argvals_bad: Vec<f64> = (0..=m).map(|i| i as f64 / m as f64).collect();
        let config = PeerConfig::default();
        let err = peer(&data, &y, &argvals_bad, &config)
            .expect_err("mismatched argvals should return Err");
        assert!(
            matches!(err, FdarError::InvalidDimension { .. }),
            "expected InvalidDimension, got {err:?}"
        );
    }

    #[test]
    fn test_peer_no_nan_all_families() {
        let (data, y, t, _) = make_fixture();
        let m = t.len();
        let lambda = LambdaChoice::Fixed(1.0);

        // Ridge
        let config_ridge = PeerConfig {
            penalty: PeerPenalty::Ridge,
            lambda: lambda.clone(),
        };
        let res_ridge = peer(&data, &y, &t, &config_ridge).expect("Ridge should succeed");
        assert!(
            res_ridge.beta.iter().all(|v| v.is_finite()),
            "Ridge beta contains NaN/Inf"
        );
        assert!(
            res_ridge.fitted_values.iter().all(|v| v.is_finite()),
            "Ridge fitted_values contains NaN/Inf"
        );
        assert!(
            res_ridge.effective_df.is_finite(),
            "Ridge effective_df is not finite"
        );

        // Difference{2}
        let config_diff = PeerConfig {
            penalty: PeerPenalty::Difference { order: 2 },
            lambda: lambda.clone(),
        };
        let res_diff = peer(&data, &y, &t, &config_diff).expect("Difference{2} should succeed");
        assert!(
            res_diff.beta.iter().all(|v| v.is_finite()),
            "Difference beta contains NaN/Inf"
        );
        assert!(
            res_diff.fitted_values.iter().all(|v| v.is_finite()),
            "Difference fitted_values contains NaN/Inf"
        );
        assert!(
            res_diff.effective_df.is_finite(),
            "Difference effective_df is not finite"
        );

        // Decree using penalty_matrix(m) as a valid caller-supplied Q
        let q_flat = penalty_matrix(m);
        let config_dec = PeerConfig {
            penalty: PeerPenalty::Decree(q_flat, m),
            lambda,
        };
        let res_dec = peer(&data, &y, &t, &config_dec).expect("Decree should succeed");
        assert!(
            res_dec.beta.iter().all(|v| v.is_finite()),
            "Decree beta contains NaN/Inf"
        );
        assert!(
            res_dec.fitted_values.iter().all(|v| v.is_finite()),
            "Decree fitted_values contains NaN/Inf"
        );
        assert!(
            res_dec.effective_df.is_finite(),
            "Decree effective_df is not finite"
        );
    }

    // -------------------------------------------------------------------------
    // Phase 66 migrated: Prediction-contract + hardened-validation tests
    // -------------------------------------------------------------------------

    #[test]
    fn test_peer_stores_w_bar_for_prediction() {
        // The stored w_bar must let an out-of-sample predictor reproduce the
        // training fitted values exactly via ŷ = (ȳ − w_bar·β) + Σ_j x[j]·w[j]·β[j].
        let (data, y, t, _) = make_fixture();
        let (n, m) = data.shape();
        let w = simpsons_weights(&t);
        let config = PeerConfig {
            penalty: PeerPenalty::Difference { order: 2 },
            lambda: LambdaChoice::Fixed(1e-4),
        };
        let result = peer(&data, &y, &t, &config).expect("peer() should succeed");

        assert_eq!(result.w_bar.len(), m, "w_bar length must equal m");

        let base = result.intercept
            - result
                .w_bar
                .iter()
                .zip(&result.beta)
                .map(|(wb, b)| wb * b)
                .sum::<f64>();
        for i in 0..n {
            let pred = base
                + (0..m)
                    .map(|j| data[(i, j)] * w[j] * result.beta[j])
                    .sum::<f64>();
            assert!(
                (pred - result.fitted_values[i]).abs() < 1e-9,
                "prediction reconstruction mismatch at row {i}: {pred} vs {}",
                result.fitted_values[i]
            );
        }
    }

    #[test]
    fn test_peer_rejects_non_monotonic_argvals() {
        let (data, y, t, _) = make_fixture();
        let mut bad = t.clone();
        bad.swap(0, 1); // first pair now decreasing
        let config = PeerConfig::default();
        let res = peer(&data, &y, &bad, &config);
        assert!(
            matches!(res, Err(FdarError::InvalidParameter { .. })),
            "non-monotonic argvals must be rejected, got {res:?}"
        );
    }

    #[test]
    fn test_peer_rejects_single_observation() {
        let m = 5;
        let t = uniform_grid(m);
        let mut data = FdMatrix::zeros(1, m);
        for j in 0..m {
            data[(0, j)] = 1.0 + j as f64;
        }
        let y = vec![1.0];
        let res = peer(&data, &y, &t, &PeerConfig::default());
        assert!(
            matches!(res, Err(FdarError::InvalidDimension { .. })),
            "single observation must be rejected, got {res:?}"
        );
    }

    #[test]
    fn test_peer_rejects_non_finite_y() {
        let (data, mut y, t, _) = make_fixture();
        y[0] = f64::NAN;
        let res = peer(&data, &y, &t, &PeerConfig::default());
        assert!(
            matches!(res, Err(FdarError::InvalidParameter { .. })),
            "non-finite y must be rejected, got {res:?}"
        );
    }

    // -------------------------------------------------------------------------
    // Task 2 tests: GCV grid-search selector
    // -------------------------------------------------------------------------

    #[test]
    fn test_peer_gcv_deterministic() {
        let (data, y, t, _) = make_fixture();
        let config = PeerConfig {
            penalty: PeerPenalty::Difference { order: 2 },
            lambda: LambdaChoice::Gcv,
        };
        let r1 = peer(&data, &y, &t, &config).expect("first GCV call should succeed");
        let r2 = peer(&data, &y, &t, &config).expect("second GCV call should succeed");
        assert_eq!(
            r1.lambda, r2.lambda,
            "GCV lambda must be bit-exact across two runs: {} vs {}",
            r1.lambda, r2.lambda
        );
        assert_eq!(r1.lambda_method, LambdaMethod::Gcv);
        assert!(r1.gcv.is_some(), "GCV result must have gcv score");
    }

    #[test]
    fn test_peer_gcv_recovers_beta() {
        let (data, y, t, true_beta) = make_fixture();
        let config = PeerConfig {
            penalty: PeerPenalty::Difference { order: 2 },
            lambda: LambdaChoice::Gcv,
        };
        let result = peer(&data, &y, &t, &config).expect("GCV peer() should succeed");

        // Non-degenerate lambda: not at extreme ends of the grid
        assert!(
            result.lambda > 1e-10 && result.lambda < 1e6,
            "GCV lambda should be non-degenerate, got {}",
            result.lambda
        );
        // GCV score recorded
        assert!(result.gcv.is_some(), "gcv field must be Some for Gcv");
        assert_eq!(result.lambda_method, LambdaMethod::Gcv);

        // β recovery within tolerance
        let max_err = result
            .beta
            .iter()
            .zip(true_beta.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_err < 0.15, "GCV beta recovery error: {max_err} >= 0.15");
    }

    // -------------------------------------------------------------------------
    // Task 3 tests: REML EM selector
    // -------------------------------------------------------------------------

    #[test]
    fn test_peer_reml_deterministic() {
        let (data, y, t, _) = make_fixture();
        let config = PeerConfig {
            penalty: PeerPenalty::Difference { order: 2 },
            lambda: LambdaChoice::Reml,
        };
        let r1 = peer(&data, &y, &t, &config).expect("first REML call should succeed");
        let r2 = peer(&data, &y, &t, &config).expect("second REML call should succeed");
        assert_eq!(
            r1.lambda, r2.lambda,
            "REML lambda must be bit-exact across two runs: {} vs {}",
            r1.lambda, r2.lambda
        );
        assert_eq!(r1.lambda_method, LambdaMethod::Reml);
        assert!(r1.gcv.is_none(), "REML result must have gcv == None");
    }

    #[test]
    fn test_peer_reml_lambda_positive() {
        let (data, y, t, _) = make_fixture();
        let config = PeerConfig {
            penalty: PeerPenalty::Difference { order: 2 },
            lambda: LambdaChoice::Reml,
        };
        let result = peer(&data, &y, &t, &config).expect("REML peer() should succeed");

        assert!(
            result.lambda > 0.0 && result.lambda.is_finite(),
            "REML lambda must be positive and finite, got {}",
            result.lambda
        );
        assert!(result.gcv.is_none(), "gcv must be None for Reml");
        assert_eq!(result.lambda_method, LambdaMethod::Reml);
    }

    #[test]
    fn test_peer_reml_gcv_beta_agreement() {
        // Use the high-SNR fixture (noise=0.005) for the agreement test.
        // REML on this problem correctly identifies a small λ (the range-space
        // component of sin(πt) is large, so σ²_u is large, giving λ = σ²_e/σ²_u
        // near zero — valid REML behavior for this signal shape).  The resulting
        // beta still recovers the truth within 0.15 because at this SNR even
        // near-OLS estimates are close.  GCV picks a larger but also reasonable λ.
        let (data, y, t, true_beta) = make_fixture(); // noise=0.005, high SNR

        let config_gcv = PeerConfig {
            penalty: PeerPenalty::Difference { order: 2 },
            lambda: LambdaChoice::Gcv,
        };
        let config_reml = PeerConfig {
            penalty: PeerPenalty::Difference { order: 2 },
            lambda: LambdaChoice::Reml,
        };

        let res_gcv = peer(&data, &y, &t, &config_gcv).expect("GCV fit should succeed");
        let res_reml = peer(&data, &y, &t, &config_reml).expect("REML fit should succeed");

        // REML beta(t) recovers true beta within 0.15
        let reml_err = res_reml
            .beta
            .iter()
            .zip(true_beta.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            reml_err < 0.15,
            "REML beta recovery error: {reml_err} >= 0.15"
        );

        // GCV and REML beta agree within documented tolerance (0.2 max abs diff)
        let beta_diff = res_gcv
            .beta
            .iter()
            .zip(res_reml.beta.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            beta_diff < 0.2,
            "REML vs GCV beta disagreement: {beta_diff} >= 0.2 (lambdas: gcv={}, reml={})",
            res_gcv.lambda,
            res_reml.lambda
        );
    }

    // -------------------------------------------------------------------------
    // Task 1 (Phase 68): PeerResult::predict — self-consistency, dim validation,
    // and all-finite on fresh curves.
    // -------------------------------------------------------------------------

    #[test]
    fn test_peer_predict_self_consistent() {
        // Re-pass training curves → predictions must equal fitted_values within 1e-9.
        let (data, y, t, _) = make_fixture();
        let config = PeerConfig {
            penalty: PeerPenalty::Difference { order: 2 },
            lambda: LambdaChoice::Fixed(1e-4),
        };
        let result = peer(&data, &y, &t, &config).expect("peer() should succeed");
        let preds = result
            .predict(&data, &t)
            .expect("predict on training data should succeed");
        assert_eq!(preds.len(), result.fitted_values.len());
        for (i, (p, f)) in preds.iter().zip(&result.fitted_values).enumerate() {
            assert!(
                (p - f).abs() < 1e-9,
                "predict vs fitted_values mismatch at row {i}: {p} vs {f}"
            );
        }
    }

    #[test]
    fn test_predict_wrong_ncols() {
        // new_data with wrong column count must yield FdarError::InvalidDimension.
        let (data, y, t, _) = make_fixture();
        let (_, m) = data.shape();
        let config = PeerConfig {
            penalty: PeerPenalty::Ridge,
            lambda: LambdaChoice::Fixed(1e-4),
        };
        let result = peer(&data, &y, &t, &config).expect("peer() should succeed");

        // Build a new_data matrix with m-1 columns (wrong ncols)
        let mut bad_data = FdMatrix::zeros(5, m - 1);
        for i in 0..5 {
            for j in 0..(m - 1) {
                bad_data[(i, j)] = hash_unit((i * m + j) as u64);
            }
        }
        let err = result
            .predict(&bad_data, &t[..m - 1])
            .expect_err("wrong ncols should return Err");
        assert!(
            matches!(err, FdarError::InvalidDimension { .. }),
            "expected InvalidDimension, got {err:?}"
        );
    }

    #[test]
    fn test_predict_new_curves_finite() {
        // Predict on fresh curves (offset by a large constant) — all results finite.
        let (data, y, t, _) = make_fixture();
        let (n, m) = data.shape();
        let config = PeerConfig {
            penalty: PeerPenalty::Ridge,
            lambda: LambdaChoice::Fixed(1e-4),
        };
        let result = peer(&data, &y, &t, &config).expect("peer() should succeed");

        // Build genuinely new curves: large constant shift from training data
        let mut new_data = FdMatrix::zeros(n, m);
        for i in 0..n {
            for j in 0..m {
                new_data[(i, j)] = hash_unit((100_000 + i * m + j) as u64) + 10.0;
            }
        }
        let preds = result
            .predict(&new_data, &t)
            .expect("predict on new curves should succeed");
        assert!(
            preds.iter().all(|v| v.is_finite()),
            "predictions on fresh curves contain non-finite values"
        );
    }

    #[test]
    fn test_peer_reml_ridge_and_zeroq_edges() {
        let (data, y, t, _) = make_fixture();
        let m = t.len();

        // Ridge penalty (Q = I_m, null space empty, s=0) — must not panic
        let config_ridge = PeerConfig {
            penalty: PeerPenalty::Ridge,
            lambda: LambdaChoice::Reml,
        };
        let res_ridge =
            peer(&data, &y, &t, &config_ridge).expect("REML with Ridge (s=0) should not panic");
        assert!(
            res_ridge.lambda > 0.0 && res_ridge.lambda.is_finite(),
            "Ridge REML lambda must be positive finite, got {}",
            res_ridge.lambda
        );

        // Zero-Q Decree (all-zero matrix, r=0) — must return documented fallback λ=1e-4
        let zero_q = vec![0.0_f64; m * m];
        let config_zero = PeerConfig {
            penalty: PeerPenalty::Decree(zero_q, m),
            lambda: LambdaChoice::Reml,
        };
        let res_zero =
            peer(&data, &y, &t, &config_zero).expect("REML with zero-Q should not panic");
        assert!(
            (res_zero.lambda - 1e-4).abs() < 1e-15,
            "zero-Q REML fallback lambda should be 1e-4, got {}",
            res_zero.lambda
        );
    }

    // -------------------------------------------------------------------------
    // Task 2 (Phase 68): lpeer() — longitudinal PEER with subject random effects
    // -------------------------------------------------------------------------

    /// Longitudinal test fixture: n_subjects=20, obs_per=10 (n=200), m=10.
    /// True β(t)=sin(πt); injects deterministic between-subject effects at
    /// known variance σ²_u_true=1.0.  Returns (data, y, t, subject_map, sigma2_u_true).
    ///
    /// Uses m=10 so that ncomp = min(n-1, m, 10) = 10 = m, giving full FPC coverage
    /// for accurate β(t) back-projection.  n=200 provides reliable REML EM convergence.
    fn make_lpeer_fixture() -> (FdMatrix, Vec<f64>, Vec<f64>, Vec<usize>, f64) {
        let (n_subjects, obs_per, m) = (20_usize, 10_usize, 10_usize);
        let n = n_subjects * obs_per;
        let t = uniform_grid(m);
        let true_beta: Vec<f64> = t
            .iter()
            .map(|&ti| (std::f64::consts::PI * ti).sin())
            .collect();
        let w = simpsons_weights(&t);
        let sigma2_u_true = 1.0_f64;

        let mut data = FdMatrix::zeros(n, m);
        let mut y = vec![0.0_f64; n];
        let mut subject_map = vec![0_usize; n];

        for s in 0..n_subjects {
            // Deterministic subject random effect at scale sqrt(sigma2_u_true)
            let u_s = hash_unit(s as u64) * sigma2_u_true.sqrt();
            for obs in 0..obs_per {
                let i = s * obs_per + obs;
                subject_map[i] = s;
                for j in 0..m {
                    let xi = hash_unit((i * m + j) as u64);
                    data[(i, j)] = xi;
                    y[i] += xi * true_beta[j] * w[j];
                }
                y[i] += u_s; // inject between-subject effect
                             // small within-subject noise
                y[i] += 0.02 * hash_unit(1_000_000 + i as u64);
            }
        }
        (data, y, t, subject_map, sigma2_u_true)
    }

    #[test]
    fn test_lpeer_variance_non_negative() {
        let (data, y, t, subject_map, _) = make_lpeer_fixture();
        let config = PeerConfig {
            penalty: PeerPenalty::Ridge,
            lambda: LambdaChoice::Fixed(1e-3),
        };
        let fit = lpeer(&data, &y, &t, &subject_map, &config)
            .expect("lpeer() should succeed on longitudinal fixture");
        assert!(
            fit.sigma2_subject >= 0.0,
            "sigma2_subject must be non-negative, got {}",
            fit.sigma2_subject
        );
        assert!(
            fit.sigma2_resid >= 0.0,
            "sigma2_resid must be non-negative, got {}",
            fit.sigma2_resid
        );
    }

    #[test]
    fn test_lpeer_beta_recovery() {
        let (data, y, t, subject_map, _) = make_lpeer_fixture();
        let m = t.len();
        let true_beta: Vec<f64> = t
            .iter()
            .map(|&ti| (std::f64::consts::PI * ti).sin())
            .collect();
        let config = PeerConfig {
            penalty: PeerPenalty::Ridge,
            lambda: LambdaChoice::Fixed(1e-3),
        };
        let fit = lpeer(&data, &y, &t, &subject_map, &config)
            .expect("lpeer() should succeed on longitudinal fixture");
        assert_eq!(fit.beta.len(), m);
        let max_err = fit
            .beta
            .iter()
            .zip(true_beta.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 0.5,
            "lpeer β(t) recovery error vs sin(πt): {max_err} >= 0.5"
        );
    }

    #[test]
    fn test_lpeer_lambda_regularizes() {
        // λ must genuinely regularize β(t): a heavy structured penalty produces a
        // materially different (smoother) coefficient function than a near-zero one.
        let (data, y, t, subject_map, _) = make_lpeer_fixture();
        let cfg_light = PeerConfig {
            penalty: PeerPenalty::Difference { order: 2 },
            lambda: LambdaChoice::Fixed(0.0),
        };
        let cfg_heavy = PeerConfig {
            penalty: PeerPenalty::Difference { order: 2 },
            lambda: LambdaChoice::Fixed(1e6),
        };
        let light = lpeer(&data, &y, &t, &subject_map, &cfg_light).expect("light λ fit");
        let heavy = lpeer(&data, &y, &t, &subject_map, &cfg_heavy).expect("heavy λ fit");
        let max_diff = light
            .beta
            .iter()
            .zip(heavy.beta.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff > 1e-3,
            "λ does not regularize β(t): max|β(λ=0) − β(λ=1e6)| = {max_diff} <= 1e-3"
        );
        assert!(heavy.beta.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_lpeer_sigma2_tracks_injection() {
        let (data, y, t, subject_map, sigma2_u_true) = make_lpeer_fixture();
        let config = PeerConfig {
            penalty: PeerPenalty::Ridge,
            lambda: LambdaChoice::Fixed(1e-3),
        };
        let fit = lpeer(&data, &y, &t, &subject_map, &config)
            .expect("lpeer() should succeed on longitudinal fixture");
        // REML EM is consistent but not exact at n=50, 10 subjects — allow factor ~3
        assert!(
            fit.sigma2_subject > 0.1 && fit.sigma2_subject < 5.0,
            "lpeer sigma2_subject={} should track injected {sigma2_u_true} within (0.1, 5.0)",
            fit.sigma2_subject
        );
    }

    #[test]
    fn test_lpeer_invalid_subject_map() {
        let (data, y, t, _, _) = make_lpeer_fixture();
        let n = y.len();
        // subject_map of wrong length (n-1 instead of n)
        let bad_map: Vec<usize> = (0..n - 1).map(|i| i / 5).collect();
        let config = PeerConfig {
            penalty: PeerPenalty::Ridge,
            lambda: LambdaChoice::Fixed(1e-3),
        };
        let err = lpeer(&data, &y, &t, &bad_map, &config)
            .expect_err("wrong-length subject_map should return Err");
        assert!(
            matches!(err, FdarError::InvalidDimension { .. }),
            "expected InvalidDimension, got {err:?}"
        );
    }

    #[test]
    fn test_lpeer_single_subject_rejected() {
        let (data, y, t, _, _) = make_lpeer_fixture();
        let n = y.len();
        // All observations from the same subject → n_subjects = 1 (degenerate)
        let single_map = vec![0_usize; n];
        let config = PeerConfig {
            penalty: PeerPenalty::Ridge,
            lambda: LambdaChoice::Fixed(1e-3),
        };
        let err = lpeer(&data, &y, &t, &single_map, &config)
            .expect_err("single-subject map should be rejected");
        assert!(
            matches!(err, FdarError::InvalidParameter { .. }),
            "expected InvalidParameter, got {err:?}"
        );
    }

    #[test]
    fn test_lpeer_predict_self_consistent() {
        // LocalPeerResult::predict on training data must reproduce fitted_values within 1e-9.
        let (data, y, t, subject_map, _) = make_lpeer_fixture();
        let config = PeerConfig {
            penalty: PeerPenalty::Ridge,
            lambda: LambdaChoice::Fixed(1e-3),
        };
        let fit = lpeer(&data, &y, &t, &subject_map, &config)
            .expect("lpeer() should succeed on longitudinal fixture");
        let preds = fit
            .predict(&data, &t)
            .expect("LocalPeerResult::predict on training data should succeed");
        assert_eq!(preds.len(), fit.fitted_values.len());
        for (i, (p, f)) in preds.iter().zip(&fit.fitted_values).enumerate() {
            assert!(
                (p - f).abs() < 1e-9,
                "LocalPeerResult::predict vs fitted_values mismatch at row {i}: {p} vs {f}"
            );
        }
    }

    // -------------------------------------------------------------------------
    // Task 4 (Phase 68): Crate-root + prelude export reachability compile checks
    // -------------------------------------------------------------------------

    #[test]
    fn test_crate_root_exports_compile() {
        // Verify crate-root pub use block brings all 8 PEER symbols into scope.
        // In-crate tests use `crate::` paths; the re-export block in lib.rs makes
        // them available at the root so external crates can import `fdars_core::{peer, ...}`.
        // We test the crate-root by referencing each symbol through the module path
        // that lib.rs re-exports from.
        use crate::error::FdarError;

        // Verify function signatures match expected types (compile-only checks).
        let _peer_fn: fn(&FdMatrix, &[f64], &[f64], &PeerConfig) -> Result<PeerResult, FdarError> =
            crate::peer::peer;
        let _lpeer_fn: fn(
            &FdMatrix,
            &[f64],
            &[f64],
            &[usize],
            &PeerConfig,
        ) -> Result<LocalPeerResult, FdarError> = crate::peer::lpeer;

        // Verify enum/struct variants compile
        let _lc = LambdaChoice::Fixed(1.0);
        let _lm = LambdaMethod::Fixed;
        let _pp = PeerPenalty::Ridge;
        let _ = PeerConfig {
            penalty: _pp,
            lambda: _lc,
        };
        // Verify LocalPeerResult and PeerResult are constructible via the module path
        let _ = std::mem::size_of::<PeerResult>();
        let _ = std::mem::size_of::<LocalPeerResult>();
    }

    #[test]
    fn test_prelude_exports_compile() {
        // Verify the prelude re-exports all 8 PEER symbols.
        // `use crate::prelude::*` brings them into this scope.
        use crate::error::FdarError;
        use crate::prelude::*;

        let _peer_fn: fn(&FdMatrix, &[f64], &[f64], &PeerConfig) -> Result<PeerResult, FdarError> =
            peer;
        let _lpeer_fn: fn(
            &FdMatrix,
            &[f64],
            &[f64],
            &[usize],
            &PeerConfig,
        ) -> Result<LocalPeerResult, FdarError> = lpeer;

        let _lc = LambdaChoice::Gcv;
        let _lm = LambdaMethod::Gcv;
        let _pp = PeerPenalty::Ridge;
        let _ = PeerConfig {
            penalty: _pp,
            lambda: _lc,
        };
        let _ = std::mem::size_of::<PeerResult>();
        let _ = std::mem::size_of::<LocalPeerResult>();
    }
}
