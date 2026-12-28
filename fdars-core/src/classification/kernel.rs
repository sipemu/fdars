//! Nonparametric kernel classifier with mixed predictors.

use crate::error::FdarError;
use crate::grid::{fpca_weights, validate_norm_grid};
use crate::helpers::l2_distance;
use crate::iter_maybe_parallel;
use crate::linalg::check_finite_input;
use crate::matrix::FdMatrix;

use super::{
    check_class_covariates, check_distances, check_not_negative, compute_accuracy,
    confusion_matrix, no_neighbours, remap_labels, ClassifResult,
};

/// Kernel sums below this have terms that underflow or are subnormal and lose digits.
const SMALLEST_RELIABLE_SUM: f64 = f64::MIN_POSITIVE / f64::EPSILON;

/// Find class with maximum score.
pub(super) fn argmax_class(scores: &[f64]) -> usize {
    scores
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map_or(0, |(c, _)| c)
}

/// Class of curve `i` by the kernel weights of the other curves (leave-one-out).
///
/// `weight(j)` is the Gaussian kernel weight of curve `j` and `ratio(j)` its distance over the
/// bandwidth, so that `weight(j) = exp(-ratio(j)^2 / 2)`. If the sums underflow, the weights are
/// taken relative to the largest one, which gives the same class without underflow. `None` if no
/// other curve is at a finite distance.
fn loo_kernel_class(
    i: usize,
    labels: &[usize],
    g: usize,
    weight: impl Fn(usize) -> f64,
    ratio: impl Fn(usize) -> f64,
) -> Option<usize> {
    let others = || (0..labels.len()).filter(|&j| j != i);
    let mut votes = vec![0.0; g];
    for j in others() {
        votes[labels[j]] += weight(j);
    }
    if votes.iter().any(|&v| v >= SMALLEST_RELIABLE_SUM) {
        return Some(argmax_class(&votes));
    }
    let nearest = others().map(&ratio).fold(f64::INFINITY, f64::min);
    if nearest == f64::INFINITY {
        return None;
    }
    votes.fill(0.0);
    for j in others() {
        let r = ratio(j);
        votes[labels[j]] += (-0.5 * (r - nearest) * (r + nearest)).exp();
    }
    Some(argmax_class(&votes))
}

/// Compute marginal rank-based scalar depth of observation i w.r.t. class c.
pub(super) fn scalar_depth_for_obs(
    cov: &FdMatrix,
    i: usize,
    class_indices: &[usize],
    p: usize,
) -> f64 {
    let nc = class_indices.len() as f64;
    if nc < 1.0 || p == 0 {
        return 0.0;
    }
    let mut depth = 0.0;
    for j in 0..p {
        let val = cov[(i, j)];
        let rank = class_indices
            .iter()
            .filter(|&&k| cov[(k, j)] <= val)
            .count() as f64;
        let u = rank / nc.max(1.0);
        depth += u.min(1.0 - u).min(0.5);
    }
    depth / p as f64
}

/// Generate bandwidth candidates from distance percentiles.
pub(super) fn bandwidth_candidates(dists: &[f64], n: usize) -> Vec<f64> {
    let mut all_dists: Vec<f64> = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            all_dists.push(dists[i * n + j]);
        }
    }
    if all_dists.is_empty() {
        return Vec::new();
    }
    crate::helpers::sort_nan_safe(&mut all_dists);
    // Distances this small are rounding errors.
    let limit = 1e-15 * all_dists.last().map_or(1.0, |d| d.min(1.0));

    (1..=20)
        .map(|p| {
            let idx = (f64::from(p) / 20.0 * (all_dists.len() - 1) as f64) as usize;
            all_dists[idx.min(all_dists.len() - 1)]
        })
        .filter(|&h| h > limit)
        .collect()
}

/// LOO classification accuracy for a single bandwidth.
fn loo_accuracy_for_bandwidth(dists: &[f64], labels: &[usize], g: usize, n: usize, h: f64) -> f64 {
    #[cfg(feature = "parallel")]
    use rayon::iter::ParallelIterator;

    let correct = iter_maybe_parallel!(0..n)
        .filter(|&i| {
            let dist = |j: usize| dists[i * n + j];
            let weight = |j| gaussian_kernel(dist(j), h);
            loo_kernel_class(i, labels, g, weight, |j| dist(j) / h) == Some(labels[i])
        })
        .count();
    correct as f64 / n as f64
}

pub(super) use crate::helpers::gaussian_kernel;

/// Nonparametric kernel classifier for functional data with optional scalar covariates.
///
/// Uses product kernel: K_func × K_scalar. Bandwidth selected by LOO-CV.
///
/// # Arguments
/// * `data` — Functional data (n × m)
/// * `y` — Class labels
/// * `argvals` — Evaluation points
/// * `scalar_covariates` — Optional scalar covariates (n × p)
/// * `h_func` — Functional bandwidth (0 = auto via LOO-CV)
/// * `h_scalar` — Scalar bandwidth (0 = auto)
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has zero rows, `y.len() != n`,
/// `argvals.len() != m`, or `scalar_covariates` does not have one row per curve.
/// Returns [`FdarError::InvalidParameter`] if `y` contains fewer than 2 distinct classes, `data` or
/// `scalar_covariates` has NaN or infinite values, or `argvals` is not finite and increasing.
///
/// # Examples
///
/// ```
/// use fdars_core::classification::fclassif_kernel;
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
/// let y: Vec<usize> = (0..20).map(|i| i / 10).collect();
/// // A bandwidth of 0 is selected by cross-validation.
/// let r = fclassif_kernel(&data, &y, &t, None, 0.0, 0.0).unwrap();
/// assert_eq!(r.accuracy, 1.0);
/// assert_eq!(r.confusion, [[10, 0], [0, 10]]);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fclassif_kernel(
    data: &FdMatrix,
    y: &[usize],
    argvals: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    h_func: f64,
    h_scalar: f64,
) -> Result<ClassifResult, FdarError> {
    let n = data.nrows();
    let m = data.ncols();
    if n == 0 || y.len() != n || argvals.len() != m {
        return Err(FdarError::InvalidDimension {
            parameter: "data/y/argvals",
            expected: "n > 0, y.len() == n, argvals.len() == m".to_string(),
            actual: format!(
                "n={}, y.len()={}, m={}, argvals.len()={}",
                n,
                y.len(),
                m,
                argvals.len()
            ),
        });
    }

    let (labels, g) = remap_labels(y);
    if g < 2 {
        return Err(FdarError::InvalidParameter {
            parameter: "y",
            message: format!("need at least 2 classes, got {g}"),
        });
    }

    check_finite_input(data.as_slice(), "data")?;
    validate_norm_grid(argvals, m, "argvals")?;
    check_class_covariates(scalar_covariates, n)?;

    let weights = fpca_weights(argvals);

    // Compute pairwise functional distances
    let func_dists = compute_pairwise_l2(data, &weights);

    // Compute pairwise scalar distances if covariates exist
    let scalar_dists = scalar_covariates.map(compute_pairwise_scalar);

    // Select bandwidths via LOO if needed
    let h_f = if h_func > 0.0 {
        h_func
    } else {
        select_bandwidth_loo(&func_dists, &labels, g, n, true)
    };
    let h_s = match &scalar_dists {
        Some(sd) if h_scalar <= 0.0 => select_bandwidth_loo(sd, &labels, g, n, false),
        _ => h_scalar,
    };

    let predicted = kernel_classify_loo(
        &func_dists,
        scalar_dists.as_deref(),
        &labels,
        g,
        n,
        h_f,
        h_s,
    )
    .map_err(|i| no_neighbours("fclassif_kernel", i))?;
    let accuracy = compute_accuracy(&labels, &predicted);
    let confusion = confusion_matrix(&labels, &predicted, g);

    Ok(ClassifResult {
        predicted,
        probabilities: None,
        accuracy,
        confusion,
        n_classes: g,
        ncomp: 0,
    })
}

/// Kernel classifier from a precomputed functional distance matrix.
///
/// Works with **any** distance matrix (elastic, DTW, Lp, or custom).
/// Bandwidth is selected via LOO-CV if `h_func <= 0`.
///
/// # Arguments
/// * `func_dists` — Flat n × n functional distance matrix (row-major)
/// * `y` — Class labels (length n, 0-indexed)
/// * `scalar_covariates` — Optional scalar covariates (n × p), uses Euclidean distance internally
/// * `h_func` — Functional bandwidth (0 = auto via LOO-CV)
/// * `h_scalar` — Scalar bandwidth (0 = auto)
///
/// # Errors
/// Returns errors if `y.len() != n`, fewer than 2 classes, `func_dists` has NaN or a negative distance
/// between two curves, or
/// `scalar_covariates` is not finite with one row per curve.
/// Returns [`FdarError::ComputationFailed`] if a curve is infinitely far from all others.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn kernel_classify_from_distances(
    func_dists: &[f64],
    y: &[usize],
    scalar_covariates: Option<&FdMatrix>,
    h_func: f64,
    h_scalar: f64,
) -> Result<ClassifResult, FdarError> {
    let n = y.len();
    if n == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "y",
            expected: "n > 0".to_string(),
            actual: "0".to_string(),
        });
    }
    if func_dists.len() != n * n {
        return Err(FdarError::InvalidDimension {
            parameter: "func_dists",
            expected: format!("{} elements (n*n)", n * n),
            actual: format!("{} elements", func_dists.len()),
        });
    }

    let (labels, g) = remap_labels(y);
    if g < 2 {
        return Err(FdarError::InvalidParameter {
            parameter: "y",
            message: format!("need at least 2 classes, got {g}"),
        });
    }

    check_distances(func_dists, "func_dists")?;
    check_not_negative(n, |i, j| func_dists[i * n + j], "func_dists")?;
    check_class_covariates(scalar_covariates, n)?;

    let scalar_dists = scalar_covariates.map(compute_pairwise_scalar);

    let h_f = if h_func > 0.0 {
        h_func
    } else {
        select_bandwidth_loo(func_dists, &labels, g, n, true)
    };
    let h_s = match &scalar_dists {
        Some(sd) if h_scalar <= 0.0 => select_bandwidth_loo(sd, &labels, g, n, false),
        _ => h_scalar,
    };

    let predicted =
        kernel_classify_loo(func_dists, scalar_dists.as_deref(), &labels, g, n, h_f, h_s)
            .map_err(|i| no_neighbours("kernel_classify_from_distances", i))?;
    let accuracy = compute_accuracy(&labels, &predicted);
    let confusion = confusion_matrix(&labels, &predicted, g);

    Ok(ClassifResult {
        predicted,
        probabilities: None,
        accuracy,
        confusion,
        n_classes: g,
        ncomp: 0,
    })
}

/// Compute pairwise L2 distances between curves.
fn compute_pairwise_l2(data: &FdMatrix, weights: &[f64]) -> Vec<f64> {
    #[cfg(feature = "parallel")]
    use rayon::iter::ParallelIterator;

    let n = data.nrows();
    // Build upper-triangle pair list, compute distances in parallel, then scatter.
    let pairs: Vec<(usize, usize)> = (0..n)
        .flat_map(|i| ((i + 1)..n).map(move |j| (i, j)))
        .collect();
    let pair_dists: Vec<(usize, usize, f64)> = iter_maybe_parallel!(pairs)
        .map(|(i, j)| {
            let ri = data.row(i);
            let rj = data.row(j);
            (i, j, l2_distance(&ri, &rj, weights))
        })
        .collect();
    let mut dists = vec![0.0; n * n];
    for (i, j, d) in pair_dists {
        dists[i * n + j] = d;
        dists[j * n + i] = d;
    }
    dists
}

/// Compute pairwise Euclidean distances between scalar covariate vectors.
pub(super) fn compute_pairwise_scalar(scalar_covariates: &FdMatrix) -> Vec<f64> {
    let n = scalar_covariates.nrows();
    let p = scalar_covariates.ncols();
    let mut dists = vec![0.0; n * n];
    for i in 0..n {
        for j in (i + 1)..n {
            let mut d_sq = 0.0;
            for k in 0..p {
                d_sq += (scalar_covariates[(i, k)] - scalar_covariates[(j, k)]).powi(2);
            }
            let d = d_sq.sqrt();
            dists[i * n + j] = d;
            dists[j * n + i] = d;
        }
    }
    dists
}

/// Select bandwidth by LOO classification accuracy.
pub(super) fn select_bandwidth_loo(
    dists: &[f64],
    labels: &[usize],
    g: usize,
    n: usize,
    is_func: bool,
) -> f64 {
    let candidates = bandwidth_candidates(dists, n);
    if candidates.is_empty() {
        return if is_func { 1.0 } else { 0.5 };
    }

    let mut best_h = candidates[0];
    let mut best_acc = 0.0;
    for &h in &candidates {
        let acc = loo_accuracy_for_bandwidth(dists, labels, g, n, h);
        if acc > best_acc {
            best_acc = acc;
            best_h = h;
        }
    }
    best_h
}

/// Classify new curves with the kernel classifier fitted to training curves.
///
/// Both bandwidths are selected on the training curves as in [`fclassif_kernel`]. The class
/// weights of a new curve are scaled by its largest kernel weight, so a curve far from all
/// training curves goes to the nearest class instead of a tie of zeros. A new curve that is infinitely far
/// from all training curves is an error, as in [`fclassif_kernel`].
pub(super) fn kernel_predict(
    train: (&FdMatrix, Option<&FdMatrix>),
    new: (&FdMatrix, Option<&FdMatrix>),
    argvals: &[f64],
    labels: &[usize],
    g: usize,
) -> Result<Vec<usize>, FdarError> {
    let n = labels.len();
    let weights = fpca_weights(argvals);
    let h_func = select_bandwidth_loo(&compute_pairwise_l2(train.0, &weights), labels, g, n, true);
    let covariates = train.1.zip(new.1).map(|(tz, nz)| {
        let h = select_bandwidth_loo(&compute_pairwise_scalar(tz), labels, g, n, false);
        (tz, nz, h)
    });

    (0..new.0.nrows())
        .map(|i| {
            let curve = new.0.row(i);
            let log_weights: Vec<f64> = (0..n)
                .map(|j| {
                    let d = l2_distance(&curve, &train.0.row(j), &weights);
                    let scalar = covariates.map_or(0.0, |(tz, nz, h)| {
                        let d_sq: f64 = (0..tz.ncols())
                            .map(|k| (nz[(i, k)] - tz[(j, k)]).powi(2))
                            .sum();
                        -d_sq / (2.0 * h * h)
                    });
                    scalar - d * d / (2.0 * h_func * h_func)
                })
                .collect();
            let largest = log_weights
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            if largest == f64::NEG_INFINITY {
                return Err(no_neighbours("kernel classifier", i));
            }
            let mut votes = vec![0.0; g];
            for (lw, &label) in log_weights.iter().zip(labels) {
                votes[label] += (lw - largest).exp();
            }
            Ok(argmax_class(&votes))
        })
        .collect()
}

/// LOO kernel classification with product kernel. The error is a curve without neighbours.
fn kernel_classify_loo(
    func_dists: &[f64],
    scalar_dists: Option<&[f64]>,
    labels: &[usize],
    g: usize,
    n: usize,
    h_func: f64,
    h_scalar: f64,
) -> Result<Vec<usize>, usize> {
    let scalar_dists = scalar_dists.filter(|_| h_scalar > 0.0);
    (0..n)
        .map(|i| {
            let func = |j: usize| func_dists[i * n + j];
            let scalar = |j: usize| scalar_dists.map(|sd| sd[i * n + j]);
            let weight = |j| {
                let ks = scalar(j).map_or(1.0, |d| gaussian_kernel(d, h_scalar));
                gaussian_kernel(func(j), h_func) * ks
            };
            let ratio = |j| {
                let rs = scalar(j).map_or(0.0, |d| d / h_scalar);
                (func(j) / h_func).hypot(rs)
            };
            loo_kernel_class(i, labels, g, weight, ratio).ok_or(i)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_from_distances_smoke() {
        let n = 6;
        let mut dists = vec![0.0; n * n];
        // Within class 0: small distances
        for i in 0..3 {
            for j in 0..3 {
                if i != j {
                    dists[i * n + j] = 0.1;
                }
            }
        }
        // Within class 1: small distances
        for i in 3..6 {
            for j in 3..6 {
                if i != j {
                    dists[i * n + j] = 0.1;
                }
            }
        }
        // Between classes: large distances
        for i in 0..3 {
            for j in 3..6 {
                dists[i * n + j] = 5.0;
                dists[j * n + i] = 5.0;
            }
        }

        let y = vec![0, 0, 0, 1, 1, 1];
        let result = kernel_classify_from_distances(&dists, &y, None, 0.5, 0.0).unwrap();
        assert_eq!(result.predicted, vec![0, 0, 0, 1, 1, 1]);
    }
}
