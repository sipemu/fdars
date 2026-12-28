use super::{
    build_design_matrix, cholesky_factor, compute_beta_se, compute_fitted, compute_ols_std_errors,
    compute_r_squared, compute_xtx, ols_solve, recover_beta_t, resolve_ncomp,
    validate_fregre_inputs, FregreCvResult, FregreLmResult, ModelSelectionResult,
    SelectionCriterion,
};
use crate::autodiff::Scalar;
use crate::cv::create_folds;
use crate::error::FdarError;
use crate::grid::{unit_grid, validate_argvals};
use crate::linalg::check_finite_regression;
use crate::matrix::FdMatrix;
use crate::new_data::{
    check_covariate_rows, check_covariates, check_curve_length, check_grid_length,
};
use crate::regression::{fdata_to_pc, project_scores_generic};

// ---------------------------------------------------------------------------
// fregre_lm: FPC-based functional linear model
// ---------------------------------------------------------------------------

/// Functional linear model with optional scalar covariates.
///
/// Fits the model: `y = α + Σ_k γ_k ξ_k + γ_z' z + ε`
/// where ξ_k are FPC scores of the functional predictor X(t) and z are scalar covariates.
/// The functional coefficient is recovered as `β(t) = Σ_k γ_k φ_k(t)`.
///
/// The curves are assumed to be observed on a uniform grid on `[0, 1]`. On another domain
/// `beta_t` and `beta_se` are off by the length of the domain, and on a non-uniform grid the
/// components differ too; use [`fregre_lm_with_argvals`] there.
///
/// # Arguments
/// * `data` - Functional predictor matrix (n × m)
/// * `y` - Scalar response vector (length n)
/// * `scalar_covariates` - Optional scalar covariates matrix (n × p), `None` for pure functional model
/// * `ncomp` - Number of FPC components (if 0, selected by GCV)
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has fewer than 3 rows,
/// zero columns, `y.len() != n`, or `scalar_covariates` row count differs from `n`.
/// Returns [`FdarError::InvalidParameter`] if `data`, `y` or `scalar_covariates` have
/// NaN or infinite values, if auto-selected `ncomp` via [`fregre_cv`] fails due to
/// invalid range, or if `ncomp` passed to FPCA is zero.
/// Returns [`FdarError::ComputationFailed`] if the SVD inside FPCA fails to
/// extract components, or if the OLS normal equations (X'X) are singular.
///
/// # Returns
/// [`FregreLmResult`] with estimated coefficients, fitted values, and diagnostics
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::scalar_on_function::fregre_lm;
///
/// // 20 curves at 30 evaluation points (each curve has a different frequency)
/// let (n, m) = (20, 30);
/// let data = FdMatrix::from_column_major(
///     (0..n * m).map(|k| {
///         let i = (k % n) as f64;
///         let j = (k / n) as f64;
///         ((i + 1.0) * j * 0.2).sin()
///     }).collect(),
///     n, m,
/// ).unwrap();
/// let y: Vec<f64> = (0..n).map(|i| (i as f64 * 0.5).sin()).collect();
/// let fit = fregre_lm(&data, &y, None, 3).unwrap();
/// assert_eq!(fit.fitted_values.len(), 20);
/// assert_eq!(fit.beta_t.len(), 30);
/// assert!(fit.r_squared >= 0.0 && fit.r_squared <= 1.0);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fregre_lm(
    data: &FdMatrix,
    y: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    ncomp: usize,
) -> Result<FregreLmResult, FdarError> {
    fregre_lm_with_argvals(data, y, &unit_grid(data.ncols()), scalar_covariates, ncomp)
}

/// [`fregre_lm`] for curves observed on the grid `argvals`.
///
/// The FPCA, the choice of `ncomp` (if 0) and `beta_t` use the inner product `∫ f(t) g(t) dt`
/// over `argvals`, so `y = α + ∫ x(t) β(t) dt + …` holds in the units of the grid.
///
/// `argvals` are the m evaluation points; the other arguments are those of [`fregre_lm`],
/// which this function reproduces bit for bit on the uniform grid on `[0, 1]`.
///
/// # Errors
///
/// In addition to the errors of [`fregre_lm`], returns [`FdarError::InvalidDimension`] if
/// `argvals.len() != m` and [`FdarError::InvalidParameter`] if `argvals` is not finite and
/// strictly increasing.
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::scalar_on_function::fregre_lm_with_argvals;
///
/// // x_i(t) = a_i + b_i t on [0, 10] and y_i = ∫ x_i(t) dt, so β(t) = 1.
/// let argvals: Vec<f64> = (0..21).map(|j| j as f64 * 0.5).collect();
/// let coef = |i: usize| ((i as f64).sin(), (i as f64 * 1.7).cos());
/// let mut data = FdMatrix::zeros(15, 21);
/// let mut y = vec![0.0; 15];
/// for i in 0..15 {
///     let (a, b) = coef(i);
///     for (j, &t) in argvals.iter().enumerate() {
///         data[(i, j)] = a + b * t;
///     }
///     y[i] = 10.0 * a + 50.0 * b;
/// }
/// let fit = fregre_lm_with_argvals(&data, &y, &argvals, None, 2).unwrap();
/// assert!(fit.beta_t.iter().all(|b| (b - 1.0).abs() < 1e-8));
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fregre_lm_with_argvals(
    data: &FdMatrix,
    y: &[f64],
    argvals: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    ncomp: usize,
) -> Result<FregreLmResult, FdarError> {
    let (n, m) = data.shape();
    validate_fregre_inputs(n, m, y, scalar_covariates)?;
    check_finite_regression(data, y, scalar_covariates)?;
    validate_argvals(argvals, m)?;

    let ncomp = resolve_ncomp(ncomp, data, y, argvals, scalar_covariates, n, m)?;

    let fpca = fdata_to_pc(data, ncomp, argvals)?;
    let mut design = build_design_matrix(&fpca.scores, ncomp, scalar_covariates, n);
    super::clear_rounding_scores(&mut design, 1, &fpca, ncomp);
    let p_total = design.ncols();
    let (coeffs, hat_diag) = ols_solve(&design, y)?;

    let fitted_values = compute_fitted(&design, &coeffs);
    let residuals: Vec<f64> = y
        .iter()
        .zip(&fitted_values)
        .map(|(&yi, &yh)| yi - yh)
        .collect();
    let (r_squared, r_squared_adj) = compute_r_squared(y, &residuals, p_total);

    let ss_res: f64 = residuals.iter().map(|r| r * r).sum();
    let df_resid = (n as f64 - p_total as f64).max(1.0);
    let residual_se = (ss_res / df_resid).sqrt();
    let sigma2 = ss_res / df_resid;

    let xtx = compute_xtx(&design);
    let l = cholesky_factor(&xtx, p_total).unwrap_or_else(|_| vec![1.0; p_total * p_total]);
    let std_errors = compute_ols_std_errors(&l, p_total, sigma2);

    let gcv = hat_diag
        .iter()
        .zip(&residuals)
        .map(|(&h, &r)| (r / (1.0 - h).max(1e-10)).powi(2))
        .sum::<f64>()
        / n as f64;

    let beta_t = recover_beta_t(&coeffs[1..=ncomp], &fpca.rotation, m);
    let beta_se = compute_beta_se(&std_errors[1..=ncomp], &fpca.rotation, m);
    let gamma: Vec<f64> = coeffs[1 + ncomp..].to_vec();

    let nf = n as f64;
    let rss = ss_res;
    let aic = nf * (rss / nf).ln() + 2.0 * p_total as f64;
    let bic = nf * (rss / nf).ln() + (nf).ln() * p_total as f64;

    Ok(FregreLmResult {
        intercept: coeffs[0],
        beta_t,
        beta_se,
        gamma,
        fitted_values,
        residuals,
        r_squared,
        r_squared_adj,
        std_errors,
        ncomp,
        fpca,
        coefficients: coeffs,
        residual_se,
        gcv,
        aic,
        bic,
        argvals: argvals.to_vec(),
    })
}

// ---------------------------------------------------------------------------
// fregre_cv: Cross-validation for K selection
// ---------------------------------------------------------------------------

/// Copy a subset of rows from src into dst.
fn copy_rows(dst: &mut FdMatrix, src: &FdMatrix, src_rows: &[usize]) {
    let ncols = src.ncols();
    for (dst_i, &src_i) in src_rows.iter().enumerate() {
        for j in 0..ncols {
            dst[(dst_i, j)] = src[(src_i, j)];
        }
    }
}

/// Compute CV error for a single K across all folds (randomized assignment).
fn cv_error_for_k(
    data: &FdMatrix,
    y: &[f64],
    argvals: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    k: usize,
    n_folds: usize,
    folds: &[usize],
) -> Result<f64, FdarError> {
    let n = data.nrows();
    let ncols = data.ncols();
    let mut total_error = 0.0;
    let mut count = 0;

    for fold in 0..n_folds {
        let train_idx: Vec<usize> = (0..n).filter(|&i| folds[i] != fold).collect();
        let test_idx: Vec<usize> = (0..n).filter(|&i| folds[i] == fold).collect();
        let n_test = test_idx.len();
        if n_test == 0 || train_idx.len() < k + 2 {
            continue;
        }

        let mut train_data = FdMatrix::zeros(train_idx.len(), ncols);
        let mut test_data = FdMatrix::zeros(n_test, ncols);
        copy_rows(&mut train_data, data, &train_idx);
        copy_rows(&mut test_data, data, &test_idx);

        let train_y: Vec<f64> = train_idx.iter().map(|&i| y[i]).collect();
        let test_y: Vec<f64> = test_idx.iter().map(|&i| y[i]).collect();

        let train_sc = scalar_covariates.map(|sc| {
            let mut m = FdMatrix::zeros(train_idx.len(), sc.ncols());
            copy_rows(&mut m, sc, &train_idx);
            m
        });
        let test_sc = scalar_covariates.map(|sc| {
            let mut m = FdMatrix::zeros(n_test, sc.ncols());
            copy_rows(&mut m, sc, &test_idx);
            m
        });

        let Ok(fit) = fregre_lm_with_argvals(&train_data, &train_y, argvals, train_sc.as_ref(), k)
        else {
            continue;
        };

        let predictions = try_predict_fregre_lm(&fit, &test_data, test_sc.as_ref())?;
        let fold_mse: f64 = predictions
            .iter()
            .zip(&test_y)
            .map(|(&yhat, &yi)| (yhat - yi).powi(2))
            .sum::<f64>()
            / n_test as f64;

        total_error += fold_mse * n_test as f64;
        count += n_test;
    }

    if count > 0 {
        Ok(total_error / count as f64)
    } else {
        Err(FdarError::ComputationFailed {
            operation: "CV error computation",
            detail: "no valid folds produced predictions; try reducing ncomp or increasing the number of observations".to_string(),
        })
    }
}

/// Collect OOF predictions and fold errors for one fold at `optimal_k`.
///
/// Writes predictions into `oof_predictions[test_idx[ti]]` and returns the fold
/// MSE (or NAN if the fold is too small or the fit fails).
fn oof_fold_predict(
    data: &FdMatrix,
    y: &[f64],
    argvals: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    folds: &[usize],
    fold: usize,
    n: usize,
    ncols: usize,
    optimal_k: usize,
    oof_predictions: &mut [f64],
) -> f64 {
    let train_idx: Vec<usize> = (0..n).filter(|&i| folds[i] != fold).collect();
    let test_idx: Vec<usize> = (0..n).filter(|&i| folds[i] == fold).collect();
    let n_test = test_idx.len();
    if n_test == 0 || train_idx.len() < optimal_k + 2 {
        return f64::NAN;
    }

    let mut train_data = FdMatrix::zeros(train_idx.len(), ncols);
    let mut test_data = FdMatrix::zeros(n_test, ncols);
    copy_rows(&mut train_data, data, &train_idx);
    copy_rows(&mut test_data, data, &test_idx);

    let train_y: Vec<f64> = train_idx.iter().map(|&i| y[i]).collect();
    let train_sc = scalar_covariates.map(|sc| {
        let mut m = FdMatrix::zeros(train_idx.len(), sc.ncols());
        copy_rows(&mut m, sc, &train_idx);
        m
    });
    let test_sc = scalar_covariates.map(|sc| {
        let mut m = FdMatrix::zeros(n_test, sc.ncols());
        copy_rows(&mut m, sc, &test_idx);
        m
    });

    if let Ok(fit) =
        fregre_lm_with_argvals(&train_data, &train_y, argvals, train_sc.as_ref(), optimal_k)
    {
        let preds = predict_fregre_lm(&fit, &test_data, test_sc.as_ref());
        let mut fold_mse = 0.0;
        for (ti, &i) in test_idx.iter().enumerate() {
            oof_predictions[i] = preds[ti];
            fold_mse += (preds[ti] - y[i]).powi(2);
        }
        fold_mse / n_test as f64
    } else {
        f64::NAN
    }
}

/// K-fold cross-validation for selecting the number of FPC components.
///
/// The curves are assumed to be observed on a uniform grid on `[0, 1]`; use
/// [`fregre_cv_with_argvals`] for any other grid.
///
/// # Arguments
/// * `data` - Functional predictor matrix (n × m)
/// * `y` - Scalar response vector (length n)
/// * `scalar_covariates` - Optional scalar covariates matrix
/// * `k_min` - Minimum number of components to test
/// * `k_max` - Maximum number of components to test
/// * `n_folds` - Number of CV folds
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has fewer rows than `n_folds` or
/// `scalar_covariates` does not have one row per curve.
/// Returns [`FdarError::InvalidParameter`] if `k_min < 1` or `k_min > k_max`, or if
/// `data`, `y` or `scalar_covariates` have NaN or infinite values.
/// Returns [`FdarError::ComputationFailed`] if no candidate K value produces a
/// valid CV error across all folds.
///
/// # Examples
///
/// ```
/// use fdars_core::scalar_on_function::fregre_cv;
/// use fdars_core::FdMatrix;
/// use std::f64::consts::TAU;
///
/// // Curves a sin(2 pi t) + b cos(2 pi t) and responses 2a - b, plus an alternating error of 0.05.
/// let n = 30;
/// let a: Vec<f64> = (0..n).map(|i| (1.3 * i as f64).sin()).collect();
/// let b: Vec<f64> = (0..n).map(|i| 0.5 * (2.1 * i as f64).cos()).collect();
/// let mut data = FdMatrix::zeros(n, 41);
/// for i in 0..n {
///     for j in 0..41 {
///         let (sin, cos) = (TAU * j as f64 / 40.0).sin_cos();
///         data[(i, j)] = a[i] * sin + b[i] * cos;
///     }
/// }
/// let y: Vec<f64> = (0..n).map(|i| 2.0 * a[i] - b[i] + 0.05 * (-1.0_f64).powi(i as i32)).collect();
/// let r = fregre_cv(&data, &y, None, 1, 2, 5).unwrap();
/// // Both components are needed. The error with two is about that of the responses, 0.05^2.
/// assert_eq!(r.optimal_k, 2);
/// assert!(r.cv_errors[0] > 0.02 && r.min_cv_error < 0.005);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fregre_cv(
    data: &FdMatrix,
    y: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    k_min: usize,
    k_max: usize,
    n_folds: usize,
) -> Result<FregreCvResult, FdarError> {
    fregre_cv_with_argvals(
        data,
        y,
        &unit_grid(data.ncols()),
        scalar_covariates,
        k_min,
        k_max,
        n_folds,
    )
}

/// [`fregre_cv`] for curves observed on the grid `argvals`.
///
/// Every fold is fitted with [`fregre_lm_with_argvals`] on the same grid.
///
/// `argvals` are the m evaluation points; the other arguments are those of [`fregre_cv`],
/// which this function reproduces bit for bit on the uniform grid on `[0, 1]`.
///
/// # Errors
///
/// In addition to the errors of [`fregre_cv`], returns [`FdarError::InvalidDimension`] if
/// `argvals.len() != m` and [`FdarError::InvalidParameter`] if `argvals` is not finite and
/// strictly increasing.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fregre_cv_with_argvals(
    data: &FdMatrix,
    y: &[f64],
    argvals: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    k_min: usize,
    k_max: usize,
    n_folds: usize,
) -> Result<FregreCvResult, FdarError> {
    let n = data.nrows();
    if n < n_folds {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: format!("at least {n_folds} rows (n_folds)"),
            actual: format!("{n}"),
        });
    }
    if k_min < 1 || k_min > k_max {
        return Err(FdarError::InvalidParameter {
            parameter: "k_min/k_max",
            message: format!("k_min={k_min} must be >= 1 and <= k_max={k_max}"),
        });
    }
    check_covariate_rows(scalar_covariates, n, "scalar_covariates")?;
    // Without this the folds that train on the bad curve would be skipped silently.
    check_finite_regression(data, y, scalar_covariates)?;
    validate_argvals(argvals, data.ncols())?;

    let k_max = k_max.min(n - 2).min(data.ncols());

    // Use randomized fold assignment (consistent seed for reproducibility)
    let folds = create_folds(n, n_folds, 42);

    let mut k_values = Vec::new();
    let mut cv_errors = Vec::new();

    for k in k_min..=k_max {
        if let Ok(err) = cv_error_for_k(data, y, argvals, scalar_covariates, k, n_folds, &folds) {
            k_values.push(k);
            cv_errors.push(err);
        }
    }

    if k_values.is_empty() {
        return Err(FdarError::ComputationFailed {
            operation: "fregre_cv",
            detail: "no valid K values produced CV errors; all candidate ncomp values failed — check data for zero-variance columns or increase n".to_string(),
        });
    }

    let (optimal_idx, &min_cv_error) = cv_errors
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .expect("checked: cv_errors is non-empty");

    let optimal_k = k_values[optimal_idx];

    // Collect OOF predictions at optimal K
    let ncols = data.ncols();
    let mut oof_predictions = vec![f64::NAN; n];
    let mut fold_errors = Vec::with_capacity(n_folds);

    for fold in 0..n_folds {
        let err = oof_fold_predict(
            data,
            y,
            argvals,
            scalar_covariates,
            &folds,
            fold,
            n,
            ncols,
            optimal_k,
            &mut oof_predictions,
        );
        fold_errors.push(err);
    }

    Ok(FregreCvResult {
        k_values: k_values.clone(),
        cv_errors,
        optimal_k,
        min_cv_error,
        oof_predictions,
        fold_assignments: folds,
        fold_errors,
    })
}

// ---------------------------------------------------------------------------
// Model selection
// ---------------------------------------------------------------------------

/// Select optimal ncomp for `fregre_lm` using AIC, BIC, or GCV.
///
/// Fits models for `ncomp = 1..=max_ncomp`, collects information criteria,
/// and returns the best ncomp under the chosen criterion.
///
/// The curves are assumed to be observed on a uniform grid on `[0, 1]`; use
/// [`model_selection_ncomp_with_argvals`] for any other grid.
///
/// # Arguments
/// * `data` — Functional predictor matrix (n × m)
/// * `y` — Scalar responses (length n)
/// * `scalar_covariates` — Optional scalar covariates (n × p)
/// * `max_ncomp` — Maximum number of FPC components to try
/// * `criterion` — Which criterion to minimise
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has fewer than 3 rows or no columns, or `y` or
/// `scalar_covariates` does not match it.
/// Returns [`FdarError::InvalidParameter`] if `max_ncomp` is zero or a value is not finite.
/// Returns [`FdarError::ComputationFailed`] if no candidate ncomp produces a
/// valid fitted model (all calls to [`fregre_lm`] fail).
#[must_use = "expensive computation whose result should not be discarded"]
pub fn model_selection_ncomp(
    data: &FdMatrix,
    y: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    max_ncomp: usize,
    criterion: SelectionCriterion,
) -> Result<ModelSelectionResult, FdarError> {
    model_selection_ncomp_with_argvals(
        data,
        y,
        &unit_grid(data.ncols()),
        scalar_covariates,
        max_ncomp,
        criterion,
    )
}

/// [`model_selection_ncomp`] for curves observed on the grid `argvals`.
///
/// Every candidate is fitted with [`fregre_lm_with_argvals`].
///
/// `argvals` are the m evaluation points; the other arguments are those of [`model_selection_ncomp`],
/// which this function reproduces bit for bit on the uniform grid on `[0, 1]`.
///
/// # Errors
///
/// In addition to the errors of [`model_selection_ncomp`], returns [`FdarError::InvalidDimension`] if
/// `argvals.len() != m` and [`FdarError::InvalidParameter`] if `argvals` is not finite and
/// strictly increasing.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn model_selection_ncomp_with_argvals(
    data: &FdMatrix,
    y: &[f64],
    argvals: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    max_ncomp: usize,
    criterion: SelectionCriterion,
) -> Result<ModelSelectionResult, FdarError> {
    if max_ncomp == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "max_ncomp",
            message: "must be >= 1".to_string(),
        });
    }

    // Failed fits are skipped, so bad input must be caught here.
    let (n, m) = data.shape();
    validate_fregre_inputs(n, m, y, scalar_covariates)?;
    check_finite_regression(data, y, scalar_covariates)?;
    validate_argvals(argvals, m)?;

    let mut criteria = Vec::with_capacity(max_ncomp);

    for k in 1..=max_ncomp {
        if let Ok(fit) = fregre_lm_with_argvals(data, y, argvals, scalar_covariates, k) {
            criteria.push((k, fit.aic, fit.bic, fit.gcv));
        }
    }

    if criteria.is_empty() {
        return Err(FdarError::ComputationFailed {
            operation: "model_selection_ncomp",
            detail: "no valid models could be fitted; all candidate ncomp values failed — check data for degeneracy or reduce the range".to_string(),
        });
    }

    let best_idx = match criterion {
        SelectionCriterion::Aic => criteria
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map_or(0, |(i, _)| i),
        SelectionCriterion::Bic => criteria
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal))
            .map_or(0, |(i, _)| i),
        SelectionCriterion::Gcv => criteria
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.3.partial_cmp(&b.3).unwrap_or(std::cmp::Ordering::Equal))
            .map_or(0, |(i, _)| i),
    };

    Ok(ModelSelectionResult {
        best_ncomp: criteria[best_idx].0,
        criteria,
    })
}

/// Predict new responses using a fitted functional linear model.
///
/// # Arguments
/// * `fit` - A fitted [`FregreLmResult`]
/// * `new_data` - New functional predictor matrix (n_new × m)
/// * `new_scalar` - Optional new scalar covariates (n_new × p)
///
/// The new curves must be on the grid of the fit; only the number of points is checked. For curves on
/// another grid use [`predict_with_argvals`](crate::scalar_on_function::FregreLmResult::predict_with_argvals).
///
/// # Invalid input
///
/// If `new_data` does not have the training grid length, or `new_scalar` does not have the shape
/// the model was fitted with (missing, extra, or a wrong number of rows or columns), every
/// prediction is NaN. Use [`try_predict_fregre_lm`] to get an error instead.
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::scalar_on_function::{fregre_lm, predict_fregre_lm};
///
/// let (n, m) = (20, 30);
/// let data = FdMatrix::from_column_major(
///     (0..n * m).map(|k| {
///         let i = (k % n) as f64;
///         let j = (k / n) as f64;
///         ((i + 1.0) * j * 0.2).sin()
///     }).collect(),
///     n, m,
/// ).unwrap();
/// let y: Vec<f64> = (0..n).map(|i| (i as f64 * 0.5).sin()).collect();
/// let fit = fregre_lm(&data, &y, None, 3).unwrap();
///
/// // Predict on same data
/// let predictions = predict_fregre_lm(&fit, &data, None);
/// assert_eq!(predictions.len(), 20);
/// ```
pub fn predict_fregre_lm(
    fit: &FregreLmResult,
    new_data: &FdMatrix,
    new_scalar: Option<&FdMatrix>,
) -> Vec<f64> {
    try_predict_fregre_lm(fit, new_data, new_scalar)
        .unwrap_or_else(|_| vec![f64::NAN; new_data.nrows()])
}

/// Fallible counterpart of [`predict_fregre_lm`].
///
/// On valid input it returns exactly the same predictions as [`predict_fregre_lm`] (bit for bit).
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `new_data` does not have the training grid length,
/// or if `new_scalar` is missing although the model has scalar covariates, is given although it
/// has none, or has the wrong number of rows or columns.
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::scalar_on_function::{fregre_lm, predict_fregre_lm, try_predict_fregre_lm};
///
/// let curves = |n: usize, m: usize| {
///     let mut x = FdMatrix::zeros(n, m);
///     for i in 0..n {
///         for j in 0..m {
///             let t = j as f64 / (m - 1) as f64;
///             x[(i, j)] = (i as f64).sin() * t + (2.0 * i as f64).cos() * t * t;
///         }
///     }
///     x
/// };
/// let data = curves(20, 31);
/// let y: Vec<f64> = (0..20).map(|i| (i as f64).sin()).collect();
/// let fit = fregre_lm(&data, &y, None, 2).unwrap();
/// let pred = try_predict_fregre_lm(&fit, &data, None).unwrap();
/// assert_eq!(pred, predict_fregre_lm(&fit, &data, None));
///
/// // Curves on another grid are an error; `predict_fregre_lm` returns NaN for them.
/// let coarse = curves(3, 16);
/// assert!(try_predict_fregre_lm(&fit, &coarse, None).is_err());
/// assert!(predict_fregre_lm(&fit, &coarse, None).iter().all(|p| p.is_nan()));
/// ```
#[must_use = "prediction result should not be discarded"]
pub fn try_predict_fregre_lm(
    fit: &FregreLmResult,
    new_data: &FdMatrix,
    new_scalar: Option<&FdMatrix>,
) -> Result<Vec<f64>, FdarError> {
    let (n_new, m) = new_data.shape();
    let ncomp = fit.ncomp;
    let p_scalar = fit.gamma.len();
    check_grid_length(new_data, fit.fpca.mean.len(), "new_data")?;
    check_covariates(new_scalar, n_new, p_scalar, "new_scalar")?;

    let mut predictions = vec![0.0; n_new];
    for i in 0..n_new {
        let mut yhat = fit.intercept;
        for k in 0..ncomp {
            let mut s = 0.0;
            for j in 0..m {
                s += (new_data[(i, j)] - fit.fpca.mean[j])
                    * fit.fpca.rotation[(j, k)]
                    * fit.fpca.weights[j];
            }
            yhat += fit.coefficients[1 + k] * s;
        }
        if let Some(sc) = new_scalar {
            for j in 0..p_scalar {
                yhat += fit.gamma[j] * sc[(i, j)];
            }
        }
        predictions[i] = yhat;
    }
    Ok(predictions)
}

/// Generic-over-`Scalar`, differentiable single-curve FPCR prediction (DOP-02).
///
/// Composes the Phase 94 [`project_scores_generic`] score projection with the
/// fitted linear combination `intercept + Σ_k coefficients[1 + k] · score_k`.
/// The **input curve** carries the scalar type `T`, so at `T = Dual` / `T = Var`
/// the returned prediction propagates exact gradients w.r.t. the curve values;
/// all model parameters (`intercept`, `coefficients`, and the FPCA `mean` /
/// `rotation` / `weights`) stay `f64`.
///
/// This is an **independent additive** autodiff entry point — it does NOT replace
/// [`predict_fregre_lm`], whose batch f64 path is left byte-identical. At `T = f64`
/// this matches `predict_fregre_lm` per curve to ~1e-14 (the two paths differ only
/// in floating-point accumulation order: `project_scores_generic` pre-folds
/// `rotation · weights` into one `f64`, while the batch kernel does three separate
/// multiplies — a rounding-level divergence, far below any meaningful tolerance).
///
/// Scalar covariates are NOT included here; the differentiable predictor is the
/// functional curve. For a prediction that also adds scalar-covariate terms, use
/// the batch [`predict_fregre_lm`].
///
/// # Invalid input
///
/// The curve must be sampled on the grid the model was fit on. If `curve.len()` differs from
/// `fit.fpca.mean.len()`, the prediction and its gradient are NaN; use
/// [`try_predict_curve_generic`] to get an error instead.
///
/// # Examples
///
/// ```
/// use fdars_core::scalar_on_function::{fregre_lm, predict_curve_generic, predict_fregre_lm};
/// use fdars_core::matrix::FdMatrix;
///
/// // Tiny synthetic fit: amplitude-scaled sinusoids (well-conditioned at ncomp=1).
/// let (n, m) = (12usize, 8usize);
/// let mut flat = vec![0.0; n * m];
/// for i in 0..n {
///     let amp = 1.0 + i as f64 * 0.2;
///     for j in 0..m {
///         let t = j as f64 / (m - 1) as f64;
///         flat[i + j * n] = amp * (std::f64::consts::PI * t).sin();
///     }
/// }
/// let data = FdMatrix::from_column_major(flat, n, m).unwrap();
/// let y: Vec<f64> = (0..n).map(|i| 1.0 + i as f64 * 0.2).collect();
/// let fit = fregre_lm(&data, &y, None, 1).unwrap();
///
/// // The generic per-curve prediction matches the batch f64 path.
/// let curve: Vec<f64> = (0..m).map(|j| data[(0, j)]).collect();
/// let g = predict_curve_generic::<f64>(&curve, &fit);
/// let batch = predict_fregre_lm(&fit, &data, None)[0];
/// assert!((g - batch).abs() < 1e-6);
/// ```
#[must_use]
pub fn predict_curve_generic<T: Scalar>(curve: &[T], fit: &FregreLmResult) -> T {
    let scores = project_scores_generic::<T>(
        curve,
        &fit.fpca.mean,
        &fit.fpca.rotation,
        &fit.fpca.weights,
        fit.ncomp,
    );
    let mut yhat = T::from_f64(fit.intercept);
    for k in 0..fit.ncomp {
        // coefficients[0] is the intercept slot; FPC coefficients start at 1 + k.
        yhat += T::from_f64(fit.coefficients[1 + k]) * scores[k];
    }
    yhat
}

/// Fallible counterpart of [`predict_curve_generic`].
///
/// On valid input it returns exactly the same prediction as [`predict_curve_generic`] (bit for
/// bit). Like there, scalar covariates are not included.
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `curve` does not have the training grid length.
#[must_use = "prediction result should not be discarded"]
pub fn try_predict_curve_generic<T: Scalar>(
    curve: &[T],
    fit: &FregreLmResult,
) -> Result<T, FdarError> {
    check_curve_length(curve.len(), fit.fpca.mean.len(), "curve")?;
    Ok(predict_curve_generic(curve, fit))
}
