//! Partially linear functional regression: scalar covariates with linear effects and a curve with a nonparametric
//! effect.

use super::nonparametric::{
    check_positive_bandwidth, compute_pairwise_distances, default_bandwidths, gaussian_kernel,
    gaussian_log_kernel, nw_stable_mean,
};
use super::{compute_r_squared, validate_fregre_inputs};
use crate::error::FdarError;
use crate::grid::validate_norm_grid;
use crate::iter_maybe_parallel;
use crate::linalg::{
    check_finite_input, check_finite_regression, cholesky_factor, cholesky_forward_back,
    is_constant, sum_of_squares,
};
use crate::matrix::FdMatrix;
use crate::new_data::{check_covariates, check_grid_length};
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

/// Result of [`fregre_plm`], for the model `y = zᵀβ + m(X) + ε`.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct FregrePlmResult {
    /// Effects β of the scalar covariates (length p). There is no intercept, it is a part of `m`.
    pub coefficients: Vec<f64>,
    /// Standard errors of `coefficients` for independent errors with the same variance, see [`fregre_plm`].
    pub std_errors: Vec<f64>,
    /// Nonparametric effect `m(Xᵢ)` of every curve (length n).
    pub curve_effects: Vec<f64>,
    /// Fitted values `zᵢᵀβ + m(Xᵢ)` (length n). The own observation is used for `m(Xᵢ)`.
    pub fitted_values: Vec<f64>,
    /// Residuals `y − ŷ` (length n).
    pub residuals: Vec<f64>,
    /// R² of the fitted values.
    pub r_squared: f64,
    /// Estimated variance of the errors: sum of squared residuals divided by `df_residual`.
    pub sigma2: f64,
    /// Residual degrees of freedom `tr((I − H)ᵀ(I − H))`, where `H` is the matrix with `ŷ = Hy`.
    pub df_residual: f64,
    /// Bandwidth of the kernel.
    pub h_func: f64,
    /// Bandwidths that were compared.
    pub bandwidths: Vec<f64>,
    /// Mean squared leave-one-out error of every bandwidth; infinite where the covariates cannot be separated from
    /// the effect of the curves.
    pub cv_errors: Vec<f64>,
    /// Prediction of every response by a fit without this observation, at `h_func` (length n). NaN if one of these
    /// fits does not exist, which is possible only for a single given bandwidth.
    pub loo_predictions: Vec<f64>,
    /// `y − Zβ`: the responses that the kernel averages in a prediction (length n).
    pub partial_residuals: Vec<f64>,
    /// Curves of the fit (n × m).
    pub data: FdMatrix,
    /// Evaluation points of the curves (length m).
    pub argvals: Vec<f64>,
}

/// Covariates and response around their means, the covariates divided by their root mean square.
///
/// The kernel smoother reproduces constants, so the means do not enter β. Without them rounding errors are smaller.
struct Centered {
    /// n × (p + 1), the last column is the response.
    columns: FdMatrix,
    means: Vec<f64>,
    scales: Vec<f64>,
}

impl Centered {
    fn new(z: &FdMatrix, y: &[f64]) -> Result<Self, FdarError> {
        let (n, p) = z.shape();
        let mut columns = FdMatrix::zeros(n, p + 1);
        let (mut means, mut scales) = (vec![0.0; p + 1], vec![1.0; p + 1]);
        for k in 0..=p {
            let raw = if k < p { z.column(k) } else { y };
            let mean = raw.iter().sum::<f64>() / n as f64;
            let centered: Vec<f64> = raw.iter().map(|v| v - mean).collect();
            let squares = sum_of_squares(&centered);
            if k < p {
                if is_constant(squares, sum_of_squares(raw)) {
                    return Err(FdarError::InvalidParameter {
                        parameter: "scalar_covariates",
                        message: format!(
                            "column {k} is constant; the effect of the curves contains the intercept"
                        ),
                    });
                }
                scales[k] = (squares / n as f64).sqrt();
            }
            let scaled = centered.iter().map(|v| v / scales[k]);
            columns
                .column_mut(k)
                .iter_mut()
                .zip(scaled)
                .for_each(|(c, v)| *c = v);
            means[k] = mean;
        }
        Ok(Self {
            columns,
            means,
            scales,
        })
    }

    fn n_covariates(&self) -> usize {
        self.columns.ncols() - 1
    }

    /// β in the units of the covariates.
    fn unscale(&self, beta: &[f64]) -> Vec<f64> {
        beta.iter().zip(&self.scales).map(|(b, s)| b / s).collect()
    }
}

/// Kernel weights of all pairs of curves (n × n, 1 on the diagonal) with their sums.
struct Kernel {
    weights: Vec<f64>,
    sums: Vec<f64>,
    h: f64,
}

impl Kernel {
    fn new(dists: &[f64], n: usize, h: f64) -> Self {
        let weights: Vec<f64> = dists.iter().map(|&d| gaussian_kernel(d, h)).collect();
        let sums = weights.chunks(n).map(|row| row.iter().sum()).collect();
        Self { weights, sums, h }
    }

    fn row(&self, i: usize) -> &[f64] {
        let n = self.sums.len();
        &self.weights[i * n..(i + 1) * n]
    }

    /// Weighted sums of the columns of `x` for every curve.
    fn weighted_sums(&self, x: &FdMatrix) -> FdMatrix {
        let (n, q) = x.shape();
        let mut out = FdMatrix::zeros(n, q);
        for k in 0..q {
            for i in 0..n {
                out[(i, k)] = self
                    .row(i)
                    .iter()
                    .zip(x.column(k))
                    .map(|(w, v)| w * v)
                    .sum();
            }
        }
        out
    }
}

/// Least squares fit of the last column of `rows` (each of length p + 1) on the others, with the Cholesky factor of
/// their cross products. `original` is the sum of squares of a covariate before the effect of the curves was removed: a
/// column of which only rounding errors are left has no effect of its own.
fn solve_last_column(
    rows: impl Iterator<Item = Vec<f64>>,
    p: usize,
    original: f64,
) -> Result<(Vec<f64>, Vec<f64>), FdarError> {
    let mut xtx = vec![0.0; p * p];
    let mut xty = vec![0.0; p];
    for r in rows {
        for a in 0..p {
            for b in 0..=a {
                xtx[a * p + b] += r[a] * r[b];
            }
            xty[a] += r[a] * r[p];
        }
    }
    if (0..p).any(|a| is_constant(xtx[a * p + a], original)) {
        return Err(not_separable());
    }
    let l = cholesky_factor(&xtx, p).map_err(|_| not_separable())?;
    let beta = cholesky_forward_back(&l, &xty, p);
    if beta.iter().all(|b| b.is_finite()) {
        Ok((beta, l))
    } else {
        Err(not_separable())
    }
}

fn not_separable() -> FdarError {
    FdarError::ComputationFailed {
        operation: "fregre_plm",
        detail:
            "the covariates are collinear, or their effects cannot be separated from that of the \
                 curves; remove covariates or use a larger bandwidth"
                .to_string(),
    }
}

/// Prediction of the (centered) response `i` by a fit without observation `i`.
///
/// `sums` are the [`Kernel::weighted_sums`] of all columns. Leaving out one observation changes every smoothed
/// value by one term, so a refit takes O(n p²) steps.
fn leave_one_out(
    i: usize,
    data: &Centered,
    kernel: &Kernel,
    sums: &FdMatrix,
    dists: &[f64],
) -> Result<f64, FdarError> {
    let x = &data.columns;
    let (n, q) = x.shape();
    let p = q - 1;
    let others = (0..n).filter(|&j| j != i);
    let rows = others.clone().map(|j| {
        let w = kernel.weights[j * n + i];
        let total = kernel.sums[j] - w;
        (0..q)
            .map(|k| x[(j, k)] - (sums[(j, k)] - w * x[(i, k)]) / total)
            .collect()
    });
    let (beta, _) = solve_last_column(rows, p, n as f64)?;
    let linear = |j: usize| (0..p).map(|k| beta[k] * x[(j, k)]).sum::<f64>();
    let log_weights: Vec<(f64, f64)> = others
        .map(|j| {
            let lw = gaussian_log_kernel(dists[i * n + j], kernel.h);
            (lw, x[(j, p)] - linear(j))
        })
        .collect();
    Ok(linear(i) + nw_stable_mean(&log_weights))
}

/// Leave-one-out predictions of all (centered) responses.
fn leave_one_out_all(
    data: &Centered,
    kernel: &Kernel,
    dists: &[f64],
) -> Result<Vec<f64>, FdarError> {
    let n = data.columns.nrows();
    let sums = kernel.weighted_sums(&data.columns);
    iter_maybe_parallel!(0..n)
        .map(|i| leave_one_out(i, data, kernel, &sums, dists))
        .collect()
}

/// Mean squared leave-one-out error, and the predictions; infinite if a fit does not exist.
fn cv_error(data: &Centered, kernel: &Kernel, dists: &[f64]) -> (f64, Vec<f64>) {
    let y = data.columns.column(data.n_covariates());
    let Ok(predictions) = leave_one_out_all(data, kernel, dists) else {
        return (f64::INFINITY, vec![f64::NAN; y.len()]);
    };
    let squares: f64 = y
        .iter()
        .zip(&predictions)
        .map(|(a, b)| (a - b).powi(2))
        .sum();
    let error = squares / y.len() as f64;
    let error = if error.is_nan() { f64::INFINITY } else { error };
    (error, predictions)
}

/// `Aᵀ` for the matrix with `β = Ay` (n × p), and `tr((I − H)ᵀ(I − H))`.
fn linear_maps(kernel: &Kernel, x_tilde: &FdMatrix, l: &[f64]) -> (FdMatrix, f64) {
    let (n, p) = x_tilde.shape();
    let smoother = |i: usize, j: usize| kernel.weights[i * n + j] / kernel.sums[i];
    // (I − W)ᵀ x̃
    let mut a = x_tilde.clone();
    for k in 0..p {
        for i in 0..n {
            for j in 0..n {
                a[(j, k)] -= smoother(i, j) * x_tilde[(i, k)];
            }
        }
    }
    for i in 0..n {
        let solved = cholesky_forward_back(l, &a.row(i), p);
        (0..p).for_each(|k| a[(i, k)] = solved[k]);
    }
    // I − H = (I − W) − x̃ A
    let mut df = 0.0;
    for i in 0..n {
        for j in 0..n {
            let identity = if i == j { 1.0 } else { 0.0 };
            let xa: f64 = (0..p).map(|k| x_tilde[(i, k)] * a[(j, k)]).sum();
            df += (identity - smoother(i, j) - xa).powi(2);
        }
    }
    (a, df)
}

/// Bandwidths to compare: those given or quantiles of the distances.
fn resolve_bandwidths(
    given: Option<&[f64]>,
    dists: &[f64],
    n: usize,
) -> Result<Vec<f64>, FdarError> {
    let Some(given) = given else {
        let candidates = default_bandwidths(dists, n);
        // Equal curves: any bandwidth gives the same weights.
        return Ok(if candidates.is_empty() {
            vec![1.0]
        } else {
            candidates
        });
    };
    if given.is_empty() {
        return Err(FdarError::InvalidParameter {
            parameter: "bandwidths",
            message: "must have at least one value".to_string(),
        });
    }
    for &h in given {
        check_positive_bandwidth(h, "bandwidths")?;
    }
    Ok(given.to_vec())
}

fn check_plm_inputs(
    data: &FdMatrix,
    y: &[f64],
    argvals: &[f64],
    z: &FdMatrix,
) -> Result<(), FdarError> {
    let (n, m) = data.shape();
    validate_fregre_inputs(n, m, y, Some(z))?;
    let p = z.ncols();
    if p == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "scalar_covariates",
            expected: "at least 1 column (without covariates use fregre_np_mixed)".to_string(),
            actual: "0 columns".to_string(),
        });
    }
    if n < p + 3 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: format!("at least {} rows for {p} covariates", p + 3),
            actual: format!("{n}"),
        });
    }
    check_finite_regression(data, y, Some(z))?;
    validate_norm_grid(argvals, m, "argvals")
}

/// Partially linear functional regression `y = zᵀβ + m(X) + ε` (Aneiros-Pérez & Vieu 2006).
///
/// The scalar covariates z have linear effects β, and the curve X has an effect m(X) of unknown form, which a
/// Nadaraya-Watson estimator with a Gaussian kernel and the L2 distance finds. With the smoother matrix
/// `Wᵢⱼ = K(d(Xᵢ, Xⱼ) / h) / Σₖ K(d(Xᵢ, Xₖ) / h)`:
///
/// 1. the effect of the curves is removed from response and covariates, `ỹ = (I − W) y` and `Z̃ = (I − W) Z`,
/// 2. β is the least squares fit of ỹ on Z̃,
/// 3. `m(x)` is the kernel mean of `y − Zβ` around x.
///
/// The model has no separate intercept, because m contains it, so constant covariates are an error. If all curves
/// are equal or `h` is infinite, the result is the linear regression with an intercept.
///
/// # Bandwidth
///
/// With several bandwidths the one with the smallest leave-one-out error is used, the first one if there are several.
/// For this, observation i is left out completely, also from β: its prediction is the one of a fit without it. The
/// default candidates are 20 quantiles (1/21 to 20/21) of the positive distances between the curves, as in
/// [`fregre_np_mixed`](super::fregre_np_mixed). The time grows with n² for each bandwidth.
///
/// # Standard errors
///
/// β is a linear function `Ay` of the responses, so for independent errors with the same variance σ² its covariance
/// is `σ² A Aᵀ`. σ² is the sum of squared residuals divided by `tr((I − H)ᵀ(I − H))` with `ŷ = Hy`. The bandwidth is
/// treated as fixed, and the bias of the kernel is not included. For linear regression (infinite `h`) these are the
/// usual standard errors.
///
/// In simulations with 50 to 200 curves and covariates that are independent of the curves, or linear in a score of
/// them, they were 1.0 to 1.2 times the true ones, and up to 1.5 times if the effect of the curves was much larger
/// than the errors; intervals of ±1.96 standard errors contained β in 95 to 100 % of cases.
///
/// **They are too small if covariate and response depend on the curves in the same curved way.** The kernel removes
/// such an effect only in part, and the rest goes into β. With `E(z | X) = c²`, an effect `c²` or `3c²` of the score c
/// on the response and a selected bandwidth, β was too large by 0.06 to 0.65 with 200 curves (standard error 0.07 to
/// 0.11), and the intervals contained it in 0 to 88 % of cases. This is a property of the method, not only of this
/// implementation. The bandwidth with the best predictions is too large for β then; compare smaller ones.
///
/// # Differences to `fregre.plm` in the R package fda.usc
///
/// For the same single bandwidth coefficients, fitted values and predictions agree with fda.usc 2.2.0. Both use the
/// own observation in the smoother of steps 1 and 3; [`fregre_np_mixed`](super::fregre_np_mixed) does not, its fitted values are the
/// leave-one-out predictions, which are here in `loo_predictions`. Differences:
///
/// * fda.usc integrates with another rule by default (coefficients of 1.5784 instead of 1.5789 in an example with 21
///   points). The numbers agree if its `metric` is the L2 distance with the weights used here: Simpson's rule, or
///   the trapezoidal rule on grids where Simpson's rule has weights that are not positive.
/// * fda.usc has 51 candidates for the bandwidth, from the 2.5 % to the 25 % quantile of the distances, times 0.575,
///   and generalized cross-validation. But version 2.2.0 computes the fit with the first bandwidth for all of them,
///   so nothing is selected: the first (by default the smallest) one is used.
/// * fda.usc has the standard errors `σ² (Z̃ᵀZ̃)⁻¹` with the residual degrees of freedom `n − tr(H) − p`.
///
/// # Arguments
/// * `data` - Curves X (n × m)
/// * `y` - Scalar responses (length n)
/// * `argvals` - Evaluation points of the curves (length m)
/// * `scalar_covariates` - Covariates z (n × p)
/// * `bandwidths` - One bandwidth in the units of the L2 distance, several to choose from, or `None` for the
///   default candidates
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if there are fewer than `p + 3` curves, no points or no covariates, or the
///   sizes do not match.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite, `argvals` is decreasing, a covariate is
///   constant, or `bandwidths` is empty or has a value that is not positive.
/// * [`FdarError::ComputationFailed`] if the covariates are collinear or cannot be separated from the effect of
///   the curves at any bandwidth.
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::scalar_on_function::{fregre_plm, predict_fregre_plm};
///
/// // Curves a t, with the effect a² of the curve and the effect 3 of the covariate.
/// let argvals: Vec<f64> = (0..21).map(|j| j as f64 / 20.0).collect();
/// let n = 80;
/// let a: Vec<f64> = (0..n).map(|i| i as f64 / 79.0).collect();
/// let z: Vec<f64> = (0..n).map(|i| (7.0 * i as f64).sin()).collect();
/// let y: Vec<f64> = (0..n).map(|i| 3.0 * z[i] + a[i] * a[i]).collect();
/// let curves = argvals.iter().flat_map(|t| a.iter().map(move |a| a * t)).collect();
/// let data = FdMatrix::from_column_major(curves, n, 21).unwrap();
/// let z = FdMatrix::from_column_major(z, n, 1).unwrap();
///
/// let fit = fregre_plm(&data, &y, &argvals, &z, None).unwrap();
/// assert!((fit.coefficients[0] - 3.0).abs() < 0.01);
///
/// // A new curve with a = 0.5 and z = 2: 0.25 + 6.
/// let new = FdMatrix::from_column_major(argvals.iter().map(|t| 0.5 * t).collect(), 1, 21).unwrap();
/// let new_z = FdMatrix::from_column_major(vec![2.0], 1, 1).unwrap();
/// let p = predict_fregre_plm(&fit, &new, &new_z).unwrap();
/// assert!((p[0] - 6.25).abs() < 0.02);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fregre_plm(
    data: &FdMatrix,
    y: &[f64],
    argvals: &[f64],
    scalar_covariates: &FdMatrix,
    bandwidths: Option<&[f64]>,
) -> Result<FregrePlmResult, FdarError> {
    check_plm_inputs(data, y, argvals, scalar_covariates)?;
    let n = data.nrows();
    let centered = Centered::new(scalar_covariates, y)?;
    let dists = compute_pairwise_distances(data, argvals);
    check_finite_input(&dists, "data")?;
    let bandwidths = resolve_bandwidths(bandwidths, &dists, n)?;

    let mut cv_errors = Vec::with_capacity(bandwidths.len());
    let mut best = (0, vec![f64::NAN; n]);
    for (b, &h) in bandwidths.iter().enumerate() {
        let (error, predictions) = cv_error(&centered, &Kernel::new(&dists, n, h), &dists);
        if b == 0 || error < cv_errors[best.0] {
            best = (b, predictions);
        }
        cv_errors.push(error);
    }
    let (best, mut loo_predictions) = best;
    if bandwidths.len() > 1 && cv_errors[best].is_infinite() {
        return Err(not_separable());
    }
    let y_mean = centered.means[centered.n_covariates()];
    loo_predictions.iter_mut().for_each(|v| *v += y_mean);

    let kernel = Kernel::new(&dists, n, bandwidths[best]);
    let fit = fit_at_bandwidth(&centered, &kernel)?;
    let fitted_values: Vec<f64> = fit.fitted.iter().map(|v| v + y_mean).collect();
    let residuals: Vec<f64> = y.iter().zip(&fitted_values).map(|(a, b)| a - b).collect();
    let coefficients = centered.unscale(&fit.beta);
    let linear: Vec<f64> = linear_effects(scalar_covariates, &coefficients);
    let (r_squared, _) = compute_r_squared(y, &residuals, 1);
    let sigma2 = sum_of_squares(&residuals) / fit.df_residual;
    Ok(FregrePlmResult {
        std_errors: centered
            .unscale(&fit.unit_errors)
            .iter()
            .map(|s| s * sigma2.sqrt())
            .collect(),
        curve_effects: fitted_values
            .iter()
            .zip(&linear)
            .map(|(f, l)| f - l)
            .collect(),
        partial_residuals: y.iter().zip(&linear).map(|(y, l)| y - l).collect(),
        coefficients,
        fitted_values,
        residuals,
        r_squared,
        sigma2,
        df_residual: fit.df_residual,
        h_func: bandwidths[best],
        bandwidths,
        cv_errors,
        loo_predictions,
        data: data.clone(),
        argvals: argvals.to_vec(),
    })
}

/// `zᵢᵀβ` for every row.
fn linear_effects(z: &FdMatrix, beta: &[f64]) -> Vec<f64> {
    let effect = |i: usize| beta.iter().enumerate().map(|(k, b)| b * z[(i, k)]).sum();
    (0..z.nrows()).map(effect).collect()
}

/// Fit of the centered and scaled data at one bandwidth.
struct ScaledFit {
    beta: Vec<f64>,
    /// Standard errors of `beta` for errors of variance 1.
    unit_errors: Vec<f64>,
    fitted: Vec<f64>,
    df_residual: f64,
}

fn fit_at_bandwidth(data: &Centered, kernel: &Kernel) -> Result<ScaledFit, FdarError> {
    let x = &data.columns;
    let (n, p) = (x.nrows(), data.n_covariates());
    let sums = kernel.weighted_sums(x);
    let mut tilde = x.clone();
    for k in 0..=p {
        for i in 0..n {
            tilde[(i, k)] -= sums[(i, k)] / kernel.sums[i];
        }
    }
    let (beta, l) = solve_last_column((0..n).map(|i| tilde.row(i)), p, n as f64)?;
    // y − ŷ = (I − W)(y − Zβ) = ỹ − Z̃β
    let fitted = (0..n)
        .map(|i| {
            let explained: f64 = (0..p).map(|k| tilde[(i, k)] * beta[k]).sum();
            x[(i, p)] - (tilde[(i, p)] - explained)
        })
        .collect();
    let mut x_tilde = FdMatrix::zeros(n, p);
    for k in 0..p {
        x_tilde.column_mut(k).copy_from_slice(tilde.column(k));
    }
    let (a, df_residual) = linear_maps(kernel, &x_tilde, &l);
    Ok(ScaledFit {
        unit_errors: (0..p).map(|k| sum_of_squares(a.column(k)).sqrt()).collect(),
        beta,
        fitted,
        df_residual,
    })
}

/// Predict the responses of new curves and covariates with a fit of [`fregre_plm`].
///
/// The prediction is `zᵀβ + m(x)`, where `m(x)` is the kernel mean of the `partial_residuals` of the fit. For the
/// curves and covariates of the fit these are its fitted values. A curve that is far from all curves of the fit gets
/// the effect of the nearest one.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if the curves are not on the grid of the fit, or `new_scalar` does not have one
///   row per curve and the columns of the fit.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite.
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::scalar_on_function::{fregre_plm, predict_fregre_plm};
///
/// // Two groups of equal curves with the effects 0 and 10, and the effect -2 of the covariate.
/// let argvals = [0.0, 0.5, 1.0];
/// let z = [0.0, 1.0, 2.0, 0.0, 1.0, 2.0];
/// let y = [0.0, -2.0, -4.0, 10.0, 8.0, 6.0];
/// let data = FdMatrix::from_column_major([0.0, 0.0, 0.0, 5.0, 5.0, 5.0].repeat(3), 6, 3).unwrap();
/// let z = FdMatrix::from_column_major(z.to_vec(), 6, 1).unwrap();
/// let fit = fregre_plm(&data, &y, &argvals, &z, Some(&[0.1])).unwrap();
///
/// let new = FdMatrix::from_column_major(vec![5.0; 3], 1, 3).unwrap();
/// let new_z = FdMatrix::from_column_major(vec![3.0], 1, 1).unwrap();
/// let p = predict_fregre_plm(&fit, &new, &new_z).unwrap();
/// assert!((p[0] - 4.0).abs() < 1e-9);
/// ```
#[must_use = "prediction result should not be discarded"]
pub fn predict_fregre_plm(
    fit: &FregrePlmResult,
    new_data: &FdMatrix,
    new_scalar: &FdMatrix,
) -> Result<Vec<f64>, FdarError> {
    let (n_train, m) = fit.data.shape();
    let n_new = new_data.nrows();
    check_grid_length(new_data, m, "new_data")?;
    check_covariates(
        Some(new_scalar),
        n_new,
        fit.coefficients.len(),
        "new_scalar",
    )?;
    check_finite_input(new_data.as_slice(), "new_data")?;
    check_finite_input(new_scalar.as_slice(), "new_scalar")?;
    let weights = crate::grid::fpca_weights(&fit.argvals);
    let linear = linear_effects(new_scalar, &fit.coefficients);
    Ok((0..n_new)
        .map(|i| {
            let curve = new_data.row(i);
            let log_weights: Vec<(f64, f64)> = (0..n_train)
                .map(|j| {
                    let d = crate::helpers::l2_distance(&curve, &fit.data.row(j), &weights);
                    (gaussian_log_kernel(d, fit.h_func), fit.partial_residuals[j])
                })
                .collect();
            linear[i] + nw_stable_mean(&log_weights)
        })
        .collect())
}
