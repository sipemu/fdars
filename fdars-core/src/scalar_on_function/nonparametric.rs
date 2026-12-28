use super::{compute_r_squared, FregreNpResult};
use crate::error::FdarError;
use crate::grid::validate_norm_grid;
use crate::linalg::{check_finite_input, check_finite_regression};
use crate::matrix::FdMatrix;
use crate::new_data::{
    check_covariate_pair, check_covariate_rows, check_curve_length, check_grid_length,
};

// ---------------------------------------------------------------------------
// Nonparametric kernel regression
// ---------------------------------------------------------------------------

/// Gaussian kernel: K(d, h) = exp(-d² / (2h²))
pub(super) fn gaussian_kernel(d: f64, h: f64) -> f64 {
    (-d * d / (2.0 * h * h)).exp()
}

/// Compute symmetric pairwise distance matrix (flat n×n).
pub(super) fn compute_pairwise_distances(data: &FdMatrix, argvals: &[f64]) -> Vec<f64> {
    let n = data.nrows();
    let weights = crate::grid::fpca_weights(argvals);
    let mut dists = vec![0.0; n * n];
    for i in 0..n {
        for j in (i + 1)..n {
            let d = crate::helpers::l2_distance(&data.row(i), &data.row(j), &weights);
            dists[i * n + j] = d;
            dists[j * n + i] = d;
        }
    }
    dists
}

/// Compute pairwise Euclidean distance matrix for scalar covariates.
pub(super) fn compute_scalar_distances(sc: &FdMatrix) -> Vec<f64> {
    let n = sc.nrows();
    let p = sc.ncols();
    let mut dists = vec![0.0; n * n];
    for i in 0..n {
        for j in (i + 1)..n {
            let mut d2 = 0.0;
            for k in 0..p {
                let diff = sc[(i, k)] - sc[(j, k)];
                d2 += diff * diff;
            }
            let d = d2.sqrt();
            dists[i * n + j] = d;
            dists[j * n + i] = d;
        }
    }
    dists
}

/// Nadaraya-Watson mean from `(log_weight, y)` pairs, stable against underflow.
///
/// Used when the plain Gaussian weights `exp(log_w)` underflow (their sum is
/// below the caller's threshold): shifting every log-weight by the maximum
/// gives the same weighted mean without underflow, i.e. the exact NW value
/// (in the limit, the mean response of the nearest neighbours). This never
/// uses the response of the point being predicted. Returns the unweighted
/// mean when no log-weight is finite and NaN for an empty input.
pub(super) fn nw_stable_mean(log_w_y: &[(f64, f64)]) -> f64 {
    if log_w_y.is_empty() {
        return f64::NAN;
    }
    let max_lw = log_w_y
        .iter()
        .map(|&(lw, _)| lw)
        .fold(f64::NEG_INFINITY, f64::max);
    if !max_lw.is_finite() {
        return log_w_y.iter().map(|&(_, yj)| yj).sum::<f64>() / log_w_y.len() as f64;
    }
    let mut num = 0.0;
    let mut den = 0.0;
    for &(lw, yj) in log_w_y {
        let w = (lw - max_lw).exp();
        num += w * yj;
        den += w;
    }
    num / den
}

/// Log of [`gaussian_kernel`]: `-d² / (2h²)`.
pub(super) fn gaussian_log_kernel(d: f64, h: f64) -> f64 {
    -d * d / (2.0 * h * h)
}

/// Underflow-safe NW LOO prediction for observation `i` (self excluded).
fn nw_loo_stable(
    i: usize,
    n: usize,
    y: &[f64],
    func_dists: &[f64],
    scalar_dists: Option<(&[f64], f64)>,
    h_func: f64,
) -> f64 {
    let pairs: Vec<(f64, f64)> = (0..n)
        .filter(|&j| j != i)
        .map(|j| {
            let mut lw = gaussian_log_kernel(func_dists[i * n + j], h_func);
            if let Some((sd, hs)) = scalar_dists {
                lw += gaussian_log_kernel(sd[i * n + j], hs);
            }
            (lw, y[j])
        })
        .collect();
    nw_stable_mean(&pairs)
}

/// Nadaraya-Watson LOO prediction for one observation.
fn nw_loo_predict(
    i: usize,
    n: usize,
    y: &[f64],
    func_dists: &[f64],
    scalar_dists: &[f64],
    h_func: f64,
    h_scalar: f64,
    has_scalar: bool,
) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for j in 0..n {
        if i == j {
            continue;
        }
        let kf = gaussian_kernel(func_dists[i * n + j], h_func);
        let ks = if has_scalar {
            gaussian_kernel(scalar_dists[i * n + j], h_scalar)
        } else {
            1.0
        };
        let w = kf * ks;
        num += w * y[j];
        den += w;
    }
    if den > 1e-15 {
        num / den
    } else {
        let sd = has_scalar.then_some((scalar_dists, h_scalar));
        nw_loo_stable(i, n, y, func_dists, sd, h_func)
    }
}

/// LOO-CV error for Nadaraya-Watson with a single bandwidth.
fn loo_cv_error(dists: &[f64], y: &[f64], n: usize, h: f64) -> f64 {
    (0..n)
        .map(|i| {
            let mut num = 0.0;
            let mut den = 0.0;
            for j in 0..n {
                if i == j {
                    continue;
                }
                let w = gaussian_kernel(dists[i * n + j], h);
                num += w * y[j];
                den += w;
            }
            let yhat = if den > 1e-15 {
                num / den
            } else {
                nw_loo_stable(i, n, y, dists, None, h)
            };
            (y[i] - yhat).powi(2)
        })
        .sum::<f64>()
        / n as f64
}

/// The positive distances between different observations in increasing order.
fn sorted_positive_distances(dists: &[f64], n: usize) -> Vec<f64> {
    let mut nonzero_dists: Vec<f64> = (0..n)
        .flat_map(|i| ((i + 1)..n).map(move |j| dists[i * n + j]))
        .filter(|&d| d > 0.0)
        .collect();
    crate::helpers::sort_nan_safe(&mut nonzero_dists);
    nonzero_dists
}

/// 20 quantiles of [`sorted_positive_distances`], from 1/21 to 20/21, as candidates for the bandwidth. None if
/// there are no positive distances.
pub(super) fn bandwidth_candidates(sorted: &[f64]) -> Vec<f64> {
    if sorted.is_empty() {
        return Vec::new();
    }
    let n_cand = 20;
    let smallest = 1e-10 * super::cv::smallest_scale(sorted);
    (1..=n_cand)
        .map(|qi| {
            let q = f64::from(qi) / f64::from(n_cand + 1);
            let idx = ((sorted.len() as f64 * q) as usize).min(sorted.len() - 1);
            sorted[idx].max(smallest)
        })
        .collect()
}

/// [`bandwidth_candidates`] for a matrix of distances.
pub(super) fn default_bandwidths(dists: &[f64], n: usize) -> Vec<f64> {
    bandwidth_candidates(&sorted_positive_distances(dists, n))
}

/// Select bandwidth by minimizing LOO-CV error on a grid of distance quantiles.
pub(super) fn select_bandwidth_loo(
    dists: &[f64],
    y: &[f64],
    n: usize,
    _other_dists: Option<&[f64]>,
) -> f64 {
    let nonzero_dists = sorted_positive_distances(dists, n);
    if nonzero_dists.is_empty() {
        return 1.0;
    }

    let mut best_h = nonzero_dists[nonzero_dists.len() / 2];
    let mut best_cv = f64::INFINITY;

    for h in bandwidth_candidates(&nonzero_dists) {
        let cv = loo_cv_error(dists, y, n, h);
        if cv < best_cv {
            best_cv = cv;
            best_h = h;
        }
    }
    best_h
}

/// Nonparametric kernel regression with mixed functional and scalar predictors.
///
/// Uses product kernels:
/// ```text
/// ŷ(x, z) = Σᵢ K_func(Xᵢ, x) · K_scalar(zᵢ, z) · yᵢ / Σᵢ K_func(Xᵢ, x) · K_scalar(zᵢ, z)
/// ```
///
/// Bandwidths are selected via leave-one-out CV if set to 0.
///
/// # Arguments
/// * `data` - Functional predictor matrix (n × m)
/// * `y` - Scalar response vector
/// * `argvals` - Grid points for integration (length m)
/// * `scalar_covariates` - Optional scalar covariates (n × p)
/// * `h_func` - Bandwidth for functional kernel (0 for automatic)
/// * `h_scalar` - Bandwidth for scalar kernel (0 for automatic)
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has fewer than 3 rows,
/// zero columns, `y.len() != n`, `argvals.len() != m`, or `scalar_covariates` row count differs from
/// `n`, and [`FdarError::InvalidParameter`] if a value is not finite, `argvals` is not increasing or has
/// no valid integration weights, or a bandwidth is NaN.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fregre_np_mixed(
    data: &FdMatrix,
    y: &[f64],
    argvals: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    h_func: f64,
    h_scalar: f64,
) -> Result<FregreNpResult, FdarError> {
    let n = data.nrows();
    if n < 3 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "at least 3 rows".to_string(),
            actual: format!("{n}"),
        });
    }
    if data.ncols() == 0 {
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
    if argvals.len() != data.ncols() {
        return Err(FdarError::InvalidDimension {
            parameter: "argvals",
            expected: format!("{}", data.ncols()),
            actual: format!("{}", argvals.len()),
        });
    }

    check_covariate_rows(scalar_covariates, n, "scalar_covariates")?;
    check_finite_regression(data, y, scalar_covariates)?;
    validate_norm_grid(argvals, data.ncols(), "argvals")?;
    check_not_nan(h_func, "h_func")?;
    check_not_nan(h_scalar, "h_scalar")?;

    let func_dists = compute_pairwise_distances(data, argvals);
    let has_scalar = scalar_covariates.is_some();
    let scalar_dists = scalar_covariates
        .map(compute_scalar_distances)
        .unwrap_or_default();

    let h_func = if h_func <= 0.0 {
        select_bandwidth_loo(&func_dists, y, n, None)
    } else {
        h_func
    };

    let h_scalar = if has_scalar && h_scalar <= 0.0 {
        select_bandwidth_loo(&scalar_dists, y, n, Some(&func_dists))
    } else {
        h_scalar
    };

    let mut fitted_values = vec![0.0; n];
    let mut cv_error = 0.0;
    for i in 0..n {
        fitted_values[i] = nw_loo_predict(
            i,
            n,
            y,
            &func_dists,
            &scalar_dists,
            h_func,
            h_scalar,
            has_scalar,
        );
        cv_error += (y[i] - fitted_values[i]).powi(2);
    }
    cv_error /= n as f64;

    let residuals: Vec<f64> = y
        .iter()
        .zip(&fitted_values)
        .map(|(&yi, &yh)| yi - yh)
        .collect();
    let (r_squared, _) = compute_r_squared(y, &residuals, 1);

    Ok(FregreNpResult {
        fitted_values,
        residuals,
        r_squared,
        h_func,
        h_scalar,
        cv_error,
    })
}

/// Nonparametric kernel regression from a precomputed functional distance matrix.
///
/// Same as [`fregre_np_mixed`] but accepts a precomputed functional distance
/// matrix, allowing any distance metric (elastic, DTW, Lp, or custom).
///
/// # Arguments
/// * `func_dists` — Flat n × n functional distance matrix (row-major)
/// * `y` — Scalar response vector (length n)
/// * `scalar_covariates` — Optional scalar covariates (n × p)
/// * `h_func` — Bandwidth for functional kernel (0 for automatic via LOO-CV)
/// * `h_scalar` — Bandwidth for scalar kernel (0 for automatic)
///
/// # Errors
/// Returns [`FdarError::InvalidDimension`] if `n < 3` or dimensions mismatch, and
/// [`FdarError::InvalidParameter`] if `y` or `scalar_covariates` has NaN or infinite values, or a
/// distance between two observations is NaN or negative, or a bandwidth is NaN. An infinite distance is
/// valid and gives the weight 0.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fregre_np_from_distances(
    func_dists: &[f64],
    y: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    h_func: f64,
    h_scalar: f64,
) -> Result<FregreNpResult, FdarError> {
    let n = y.len();
    if n < 3 {
        return Err(FdarError::InvalidDimension {
            parameter: "y",
            expected: "at least 3 elements".to_string(),
            actual: format!("{n}"),
        });
    }
    if func_dists.len() != n * n {
        return Err(FdarError::InvalidDimension {
            parameter: "func_dists",
            expected: format!("{} elements (n*n)", n * n),
            actual: format!("{} elements", func_dists.len()),
        });
    }
    check_covariate_rows(scalar_covariates, n, "scalar_covariates")?;
    check_finite_input(y, "y")?;
    if let Some(z) = scalar_covariates {
        check_finite_input(z.as_slice(), "scalar_covariates")?;
    }
    // The diagonal does not enter leave-one-out predictions.
    let invalid = |d: f64| d.is_nan() || d < 0.0;
    if let Some(k) = (0..n * n).find(|&k| k / n != k % n && invalid(func_dists[k])) {
        let problem = if func_dists[k].is_nan() {
            "NaN"
        } else {
            "negative distances"
        };
        return Err(FdarError::InvalidParameter {
            parameter: "func_dists",
            message: format!(
                "must not contain {problem}, found one at ({}, {})",
                k / n,
                k % n
            ),
        });
    }
    check_not_nan(h_func, "h_func")?;
    check_not_nan(h_scalar, "h_scalar")?;

    let has_scalar = scalar_covariates.is_some();
    let scalar_dists = scalar_covariates
        .map(compute_scalar_distances)
        .unwrap_or_default();

    let h_func = if h_func <= 0.0 {
        select_bandwidth_loo(func_dists, y, n, None)
    } else {
        h_func
    };

    let h_scalar = if has_scalar && h_scalar <= 0.0 {
        select_bandwidth_loo(&scalar_dists, y, n, Some(func_dists))
    } else {
        h_scalar
    };

    let mut fitted_values = vec![0.0; n];
    let mut cv_error = 0.0;
    for i in 0..n {
        fitted_values[i] = nw_loo_predict(
            i,
            n,
            y,
            func_dists,
            &scalar_dists,
            h_func,
            h_scalar,
            has_scalar,
        );
        cv_error += (y[i] - fitted_values[i]).powi(2);
    }
    cv_error /= n as f64;

    let residuals: Vec<f64> = y
        .iter()
        .zip(&fitted_values)
        .map(|(&yi, &yh)| yi - yh)
        .collect();
    let (r_squared, _) = compute_r_squared(y, &residuals, 1);

    Ok(FregreNpResult {
        fitted_values,
        residuals,
        r_squared,
        h_func,
        h_scalar,
        cv_error,
    })
}

/// Predict using Nadaraya-Watson from precomputed train-test functional distances.
///
/// # Arguments
/// * `train_test_func_dists` — Flat n_new × n_train distance matrix (row-major):
///   element `[i*n_train+j]` is distance from new observation i to training observation j
/// * `y` — Training responses (length n_train)
/// * `train_test_scalar_dists` — Optional flat n_new × n_train scalar distances
/// * `n_new` — Number of new observations
/// * `h_func` — Functional bandwidth
/// * `h_scalar` — Scalar bandwidth
///
/// A new curve so far from the training curves that all kernel weights underflow still gets the
/// weighted mean (in the limit, the response of the nearest training curve). A new curve with NaN
/// is predicted as NaN.
///
/// # Invalid input
///
/// If there are no training responses, a distance matrix does not have `n_new * n_train`
/// entries, or a bandwidth is not positive (`h_scalar` only if scalar distances are given), every prediction is NaN. Use [`try_predict_fregre_np_from_distances`] to get an error
/// instead.
pub fn predict_fregre_np_from_distances(
    train_test_func_dists: &[f64],
    y: &[f64],
    train_test_scalar_dists: Option<&[f64]>,
    n_new: usize,
    h_func: f64,
    h_scalar: f64,
) -> Vec<f64> {
    try_predict_fregre_np_from_distances(
        train_test_func_dists,
        y,
        train_test_scalar_dists,
        n_new,
        h_func,
        h_scalar,
    )
    .unwrap_or_else(|_| vec![f64::NAN; n_new])
}

/// Require a flat `n_new * n_train` distance matrix.
fn check_distances(
    len: usize,
    n_new: usize,
    n_train: usize,
    parameter: &'static str,
) -> Result<(), FdarError> {
    if n_new.checked_mul(n_train) != Some(len) {
        return Err(FdarError::InvalidDimension {
            parameter,
            expected: format!("{n_new} x {n_train} entries (n_new x n_train)"),
            actual: format!("{len}"),
        });
    }
    Ok(())
}

/// Require training data for a kernel-weighted mean.
fn check_n_train(n_train: usize, parameter: &'static str) -> Result<(), FdarError> {
    if n_train == 0 {
        return Err(FdarError::InvalidDimension {
            parameter,
            expected: "at least 1 training observation".to_string(),
            actual: "0".to_string(),
        });
    }
    Ok(())
}

/// Reject a NaN bandwidth; 0 and below select it automatically.
fn check_not_nan(h: f64, parameter: &'static str) -> Result<(), FdarError> {
    if h.is_nan() {
        return Err(FdarError::InvalidParameter {
            parameter,
            message: "bandwidth must not be NaN".to_string(),
        });
    }
    Ok(())
}

/// Require a bandwidth above zero (infinity gives equal weights).
pub(super) fn check_positive_bandwidth(h: f64, parameter: &'static str) -> Result<(), FdarError> {
    if h > 0.0 {
        return Ok(());
    }
    Err(FdarError::InvalidParameter {
        parameter,
        message: format!("bandwidth must be positive, got {h}"),
    })
}

/// [`nw_stable_mean`] for a curve far from all training curves; NaN if its distances are NaN or
/// too large to compare.
fn nw_far_mean(log_w_y: Vec<(f64, f64)>) -> f64 {
    let comparable = log_w_y.iter().any(|(lw, _)| lw.is_finite());
    if !comparable || log_w_y.iter().any(|(lw, _)| lw.is_nan()) {
        return f64::NAN;
    }
    nw_stable_mean(&log_w_y)
}

/// Fallible counterpart of [`predict_fregre_np_from_distances`].
///
/// On valid input it returns exactly the same predictions as
/// [`predict_fregre_np_from_distances`] (bit for bit).
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `y` is empty or a distance matrix does not have
/// `n_new * y.len()` entries.
/// Returns [`FdarError::InvalidParameter`] if `h_func` is not positive, or `h_scalar` is not
/// positive although scalar distances are given.
#[must_use = "prediction result should not be discarded"]
pub fn try_predict_fregre_np_from_distances(
    train_test_func_dists: &[f64],
    y: &[f64],
    train_test_scalar_dists: Option<&[f64]>,
    n_new: usize,
    h_func: f64,
    h_scalar: f64,
) -> Result<Vec<f64>, FdarError> {
    let n_train = y.len();
    check_n_train(n_train, "y")?;
    check_distances(
        train_test_func_dists.len(),
        n_new,
        n_train,
        "train_test_func_dists",
    )?;
    if let Some(sd) = train_test_scalar_dists {
        check_distances(sd.len(), n_new, n_train, "train_test_scalar_dists")?;
        check_positive_bandwidth(h_scalar, "h_scalar")?;
    }
    check_positive_bandwidth(h_func, "h_func")?;

    let log_weight = |i: usize, j: usize| {
        let k = i * n_train + j;
        gaussian_log_kernel(train_test_func_dists[k], h_func)
            + train_test_scalar_dists.map_or(0.0, |sd| gaussian_log_kernel(sd[k], h_scalar))
    };

    Ok((0..n_new)
        .map(|i| {
            let mut num = 0.0;
            let mut den = 0.0;
            for j in 0..n_train {
                let kf = gaussian_kernel(train_test_func_dists[i * n_train + j], h_func);
                let ks = match train_test_scalar_dists {
                    Some(sd) => gaussian_kernel(sd[i * n_train + j], h_scalar),
                    None => 1.0,
                };
                let w = kf * ks;
                num += w * y[j];
                den += w;
            }
            if den > 1e-15 {
                num / den
            } else {
                nw_far_mean((0..n_train).map(|j| (log_weight(i, j), y[j])).collect())
            }
        })
        .collect())
}

/// Predict new responses using a fitted nonparametric model.
///
/// `train_data`, `new_data` and `argvals` must be on the same grid. Scalar covariates enter the
/// kernel only if both `train_scalar` and `new_scalar` are given.
///
/// A new curve so far from the training curves that all kernel weights underflow still gets the
/// weighted mean (in the limit, the response of the nearest training curve). A new curve with NaN
/// is predicted as NaN.
///
/// # Invalid input
///
/// Every prediction is NaN if `h_func` is not positive, if `h_scalar` is not positive although
/// covariates are given, if there are no training curves, if the grid lengths differ, if `y`
/// does not have one value per training curve, or if the covariates are given for only one of the
/// two data sets, have different columns, or do not have one row per curve. Use
/// [`try_predict_fregre_np`] to get an error instead.
///
/// # Examples
///
/// ```
/// use fdars_core::scalar_on_function::predict_fregre_np;
/// use fdars_core::FdMatrix;
///
/// // Constant curves 0, 1 and 10 with the responses 2, 4 and 50.
/// let t: Vec<f64> = (0..11).map(|j| j as f64 / 10.0).collect();
/// let train = FdMatrix::from_column_major([0.0, 1.0, 10.0].repeat(11), 3, 11).unwrap();
/// let y = [2.0, 4.0, 50.0];
/// // A curve in the middle of the first two gets the mean of their responses.
/// let new = FdMatrix::from_column_major(vec![0.5; 11], 1, 11).unwrap();
/// let p = predict_fregre_np(&train, &y, None, &new, None, &t, 0.5, 1.0);
/// assert!((p[0] - 3.0).abs() < 1e-9);
/// ```
pub fn predict_fregre_np(
    train_data: &FdMatrix,
    y: &[f64],
    train_scalar: Option<&FdMatrix>,
    new_data: &FdMatrix,
    new_scalar: Option<&FdMatrix>,
    argvals: &[f64],
    h_func: f64,
    h_scalar: f64,
) -> Vec<f64> {
    try_predict_fregre_np(
        train_data,
        y,
        train_scalar,
        new_data,
        new_scalar,
        argvals,
        h_func,
        h_scalar,
    )
    .unwrap_or_else(|_| vec![f64::NAN; new_data.nrows()])
}

/// Fallible counterpart of [`predict_fregre_np`].
///
/// On valid input it returns exactly the same predictions as [`predict_fregre_np`] (bit for bit).
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if there are no training curves, if `new_data` or
/// `argvals` does not have the training grid length, if `y` does not have one value per training
/// curve, or if the scalar covariates are given for only one of the two data sets, have different
/// columns, or do not have one row per curve.
/// Returns [`FdarError::InvalidParameter`] if `h_func` is not positive, or `h_scalar` is not
/// positive although covariates are given.
#[must_use = "prediction result should not be discarded"]
pub fn try_predict_fregre_np(
    train_data: &FdMatrix,
    y: &[f64],
    train_scalar: Option<&FdMatrix>,
    new_data: &FdMatrix,
    new_scalar: Option<&FdMatrix>,
    argvals: &[f64],
    h_func: f64,
    h_scalar: f64,
) -> Result<Vec<f64>, FdarError> {
    let (n_train, m) = train_data.shape();
    let n_new = new_data.nrows();
    check_n_train(n_train, "train_data")?;
    if y.len() != n_train {
        return Err(FdarError::InvalidDimension {
            parameter: "y",
            expected: format!("{n_train} (one per training curve)"),
            actual: format!("{}", y.len()),
        });
    }
    check_grid_length(new_data, m, "new_data")?;
    check_curve_length(argvals.len(), m, "argvals")?;
    check_covariate_pair(
        (train_scalar, n_train, "train_scalar"),
        (new_scalar, n_new, "new_scalar"),
    )?;
    check_positive_bandwidth(h_func, "h_func")?;
    if new_scalar.is_some() && train_scalar.is_some() {
        check_positive_bandwidth(h_scalar, "h_scalar")?;
    }
    let weights = crate::grid::fpca_weights(argvals);
    let func_dist = |new_row: &[f64], j: usize| {
        crate::helpers::l2_distance(new_row, &train_data.row(j), &weights)
    };
    let scalar_dist = |i: usize, j: usize| {
        let (ns, ts) = new_scalar.zip(train_scalar)?;
        let d2: f64 = (0..ns.ncols())
            .map(|k| (ns[(i, k)] - ts[(j, k)]).powi(2))
            .sum();
        Some(d2.sqrt())
    };
    let log_weight = |i: usize, j: usize| {
        gaussian_log_kernel(func_dist(&new_data.row(i), j), h_func)
            + scalar_dist(i, j).map_or(0.0, |d| gaussian_log_kernel(d, h_scalar))
    };

    Ok((0..n_new)
        .map(|i| {
            let new_row = new_data.row(i);
            let mut num = 0.0;
            let mut den = 0.0;
            for j in 0..n_train {
                let kf = gaussian_kernel(func_dist(&new_row, j), h_func);
                let ks = scalar_dist(i, j).map_or(1.0, |d| gaussian_kernel(d, h_scalar));
                let w = kf * ks;
                num += w * y[j];
                den += w;
            }
            if den > 1e-15 {
                num / den
            } else {
                nw_far_mean((0..n_train).map(|j| (log_weight(i, j), y[j])).collect())
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fregre_np_from_distances_smoke() {
        let n = 10;
        let y: Vec<f64> = (0..n).map(|i| i as f64).collect();
        // Simple distances: d(i,j) = |i-j|
        let mut dists = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                dists[i * n + j] = (i as f64 - j as f64).abs();
            }
        }
        let result = fregre_np_from_distances(&dists, &y, None, 0.0, 0.0).unwrap();
        assert_eq!(result.fitted_values.len(), n);
        assert!(result.r_squared > 0.0);
    }

    #[test]
    fn nw_stable_mean_matches_shifted_weights() {
        // weights exp(-1000), exp(-1001) underflow-free after shifting:
        // mean = (1*2 + e^-1*5) / (1 + e^-1)
        let got = nw_stable_mean(&[(-1000.0, 2.0), (-1001.0, 5.0)]);
        let w = (-1.0f64).exp();
        assert!((got - (2.0 + 5.0 * w) / (1.0 + w)).abs() < 1e-14);
        assert!(nw_stable_mean(&[]).is_nan());
        assert_eq!(
            nw_stable_mean(&[(f64::NEG_INFINITY, 1.0), (f64::NEG_INFINITY, 3.0)]),
            2.0
        );
    }

    #[test]
    fn np_loo_isolated_point_does_not_use_own_response() {
        // GH #112 sibling: observation 3 is far from the rest, so with h = 1
        // its Gaussian weights underflow. The LOO fit must not fall back to
        // y[3] (zero residual); the exact NW value is ~ y of its nearest
        // neighbour (index 0, d = 100 vs 101, 102).
        let n = 4;
        let y = [1.0, 2.0, 3.0, 50.0];
        let mut d = vec![0.0; n * n];
        let set = |d: &mut Vec<f64>, i: usize, j: usize, v: f64| {
            d[i * n + j] = v;
            d[j * n + i] = v;
        };
        set(&mut d, 0, 1, 1.0);
        set(&mut d, 0, 2, 1.0);
        set(&mut d, 1, 2, 1.0);
        set(&mut d, 3, 0, 100.0);
        set(&mut d, 3, 1, 101.0);
        set(&mut d, 3, 2, 102.0);
        let r = fregre_np_from_distances(&d, &y, None, 1.0, 0.0).unwrap();
        assert!(
            (r.fitted_values[3] - 1.0).abs() < 1e-12,
            "{:?}",
            r.fitted_values
        );
        assert!((r.residuals[3] - 49.0).abs() < 1e-12);
        // Bandwidth-selection path (loo_cv_error) agrees with the fit path.
        let cv = loo_cv_error(&d, &y, n, 1.0);
        assert!((cv - r.cv_error).abs() < 1e-12);
    }

    #[test]
    fn np_cv_tiny_bandwidth_no_self_leak() {
        // GH #112 sibling in fregre_np_cv: with a bandwidth so small that
        // every Gaussian weight underflows, the old fallback predicted each
        // held-out curve by its own response (CV error exactly 0).
        let n = 10;
        let m = 5;
        let argvals: Vec<f64> = (0..m).map(|j| j as f64 / (m - 1) as f64).collect();
        let mut data = FdMatrix::zeros(n, m);
        for i in 0..n {
            for j in 0..m {
                data[(i, j)] = i as f64;
            }
        }
        let y: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 0.0 } else { 1.0 }).collect();
        let r =
            crate::scalar_on_function::fregre_np_cv(&data, &y, &argvals, 5, Some(&[0.01]), None)
                .unwrap();
        // Nearest curves are adjacent indices with the opposite label, so the
        // honest error is large (the nearest-neighbour limit).
        assert!(r.cv_errors[0] > 0.5, "{:?}", r.cv_errors);
    }

    #[test]
    fn predict_from_distances_smoke() {
        let n_train = 10;
        let y: Vec<f64> = (0..n_train).map(|i| i as f64).collect();
        let n_new = 3;
        // Train-test distances
        let mut dists = vec![0.0; n_new * n_train];
        for i in 0..n_new {
            for j in 0..n_train {
                dists[i * n_train + j] = ((i + 1) as f64 - j as f64).abs();
            }
        }
        let preds = predict_fregre_np_from_distances(&dists, &y, None, n_new, 2.0, 0.0);
        assert_eq!(preds.len(), n_new);
        assert!(preds.iter().all(|p| p.is_finite()));
    }
}
