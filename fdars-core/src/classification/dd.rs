//! Depth-based DD-classifier.

use crate::depth::fraiman_muniz_1d;
use crate::error::FdarError;
use crate::linalg::check_finite_input;
use crate::matrix::FdMatrix;

use super::cv::extract_class_data;
use super::kernel::{argmax_class, scalar_depth_for_obs};
use super::{
    check_class_covariates, compute_accuracy, confusion_matrix, remap_labels, ClassifResult,
};

/// Compute depth of all observations w.r.t. each class.
fn compute_class_depths(data: &FdMatrix, class_indices: &[Vec<usize>], n: usize) -> FdMatrix {
    let g = class_indices.len();
    let mut depth_scores = FdMatrix::zeros(n, g);
    for c in 0..g {
        if class_indices[c].is_empty() {
            continue;
        }
        let class_data = extract_class_data(data, &class_indices[c]);
        let depths = fraiman_muniz_1d(data, &class_data, true);
        for i in 0..n {
            depth_scores[(i, c)] = depths[i];
        }
    }
    depth_scores
}

/// Blend functional depth scores with scalar rank depth from covariates.
pub(super) fn blend_scalar_depths(
    depth_scores: &mut FdMatrix,
    cov: &FdMatrix,
    class_indices: &[Vec<usize>],
    n: usize,
) {
    let g = class_indices.len();
    let p = cov.ncols();
    for c in 0..g {
        for i in 0..n {
            let sd = scalar_depth_for_obs(cov, i, &class_indices[c], p);
            depth_scores[(i, c)] = 0.7 * depth_scores[(i, c)] + 0.3 * sd;
        }
    }
}

/// Squared distances to the centres of the classes, in units of the spread of each class, for curves with
/// the same depth in several classes.
struct ClassCentres<'a> {
    values: &'a FdMatrix,
    /// Mean of every class at every point.
    means: Vec<Vec<f64>>,
    /// Points in one unit: the same for all for curves, one each for covariates.
    spreads: Vec<Vec<f64>>,
}

impl<'a> ClassCentres<'a> {
    /// `joint` for curves, whose points have the same unit.
    fn new(values: &'a FdMatrix, class_indices: &[Vec<usize>], joint: bool) -> Self {
        let m = values.ncols();
        let mut means = Vec::with_capacity(class_indices.len());
        let mut sums = Vec::with_capacity(class_indices.len());
        for members in class_indices {
            let count = members.len().max(1) as f64;
            let over = |f: &dyn Fn(f64) -> f64, j: usize| -> f64 {
                members.iter().map(|&i| f(values[(i, j)])).sum()
            };
            let mean: Vec<f64> = (0..m).map(|j| over(&|v| v, j) / count).collect();
            let sum: Vec<f64> = (0..m)
                .map(|j| over(&|v| (v - mean[j]).powi(2), j))
                .collect();
            let total = sum.iter().sum::<f64>();
            sums.push(if joint { vec![total; m] } else { sum });
            means.push(mean);
        }
        // A class without spread of its own gets that of all classes.
        let members: usize = class_indices.iter().map(Vec::len).sum();
        let present = class_indices.iter().filter(|c| !c.is_empty()).count();
        let freedom = members.saturating_sub(present).max(1) as f64;
        let spreads = (0..class_indices.len())
            .map(|c| {
                let own = class_indices[c].len().saturating_sub(1).max(1) as f64;
                (0..m)
                    .map(|j| {
                        let pooled = sums.iter().map(|s| s[j]).sum::<f64>() / freedom;
                        let candidates = [sums[c][j] / own, pooled, 1.0];
                        candidates.into_iter().find(|&v| v > 0.0).unwrap_or(1.0)
                    })
                    .collect()
            })
            .collect();
        Self {
            values,
            means,
            spreads,
        }
    }

    fn distance(&self, i: usize, c: usize) -> f64 {
        (0..self.values.ncols())
            .map(|j| (self.values[(i, j)] - self.means[c][j]).powi(2) / self.spreads[c][j])
            .sum()
    }
}

/// Classes of the curves `idx`: the largest depth, and for equal depths the nearest centre.
fn deepest_classes(
    data: &FdMatrix,
    scalar_covariates: Option<&FdMatrix>,
    class_indices: &[Vec<usize>],
    depth_scores: &FdMatrix,
    idx: &[usize],
) -> Vec<usize> {
    let curves = ClassCentres::new(data, class_indices, true);
    let covariates = scalar_covariates
        .filter(|z| z.ncols() > 0)
        .map(|z| ClassCentres::new(z, class_indices, false));
    // The weights of the depths.
    let distance = |i: usize, c: usize| match &covariates {
        None => curves.distance(i, c),
        Some(z) => 0.7 * curves.distance(i, c) + 0.3 * z.distance(i, c) / z.values.ncols() as f64,
    };
    idx.iter()
        .map(|&i| {
            let scores = depth_scores.row(i);
            let class = argmax_class(&scores);
            let tied = (0..scores.len()).filter(|&c| scores[c] == scores[class]);
            let mut best = (f64::INFINITY, class);
            for c in tied {
                let d = distance(i, c);
                if d <= best.0 {
                    best = (d, c);
                }
            }
            best.1
        })
        .collect()
}

/// Classify the curves `test_idx` by their depth in the classes formed by the curves `train_idx`,
/// with the depths of [`fclassif_dd`]. `labels` has the class of every curve of `data`. A class without
/// training curves is never predicted.
pub(super) fn dd_predict(
    data: &FdMatrix,
    scalar_covariates: Option<&FdMatrix>,
    labels: &[usize],
    g: usize,
    train_idx: &[usize],
    test_idx: &[usize],
) -> Vec<usize> {
    let class_indices: Vec<Vec<usize>> = (0..g)
        .map(|c| {
            train_idx
                .iter()
                .copied()
                .filter(|&i| labels[i] == c)
                .collect()
        })
        .collect();
    let n = data.nrows();
    let mut depth_scores = compute_class_depths(data, &class_indices, n);
    if let Some(cov) = scalar_covariates {
        blend_scalar_depths(&mut depth_scores, cov, &class_indices, n);
    }
    for c in (0..g).filter(|&c| class_indices[c].is_empty()) {
        depth_scores.column_mut(c).fill(f64::NEG_INFINITY);
    }
    deepest_classes(
        data,
        scalar_covariates,
        &class_indices,
        &depth_scores,
        test_idx,
    )
}

/// Depth-based DD-classifier for functional data.
///
/// A curve goes to the class in which it is deepest. If several classes have this depth, for example 0 for a
/// curve beside all classes, it goes to the one with the nearest mean curve, in units of the spread of the
/// class (GH #150).
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has zero rows, `y.len() != n`, or
/// `scalar_covariates` does not have one row per curve.
/// Returns [`FdarError::InvalidParameter`] if `y` contains fewer than 2 distinct classes, or
/// `data` or `scalar_covariates` has NaN or infinite values.
///
/// # Examples
///
/// ```
/// use fdars_core::classification::fclassif_dd;
/// use fdars_core::FdMatrix;
/// use std::f64::consts::TAU;
///
/// // Two groups of 10 curves around sin(2 pi t) and sin(2 pi t) + 2.
/// let mut data = FdMatrix::zeros(20, 31);
/// for i in 0..20 {
///     let (a, b) = (0.3 * (1.7 * i as f64).sin(), 0.3 * (2.9 * i as f64).cos());
///     for j in 0..31 {
///         let level = if i < 10 { 0.0 } else { 2.0 };
///         data[(i, j)] = level + a + (1.0 + b) * (TAU * j as f64 / 30.0).sin();
///     }
/// }
/// let y: Vec<usize> = (0..20).map(|i| i / 10).collect();
/// let r = fclassif_dd(&data, &y, None).unwrap();
/// assert_eq!(r.accuracy, 1.0);
/// assert_eq!(r.confusion, [[10, 0], [0, 10]]);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fclassif_dd(
    data: &FdMatrix,
    y: &[usize],
    scalar_covariates: Option<&FdMatrix>,
) -> Result<ClassifResult, FdarError> {
    let n = data.nrows();
    if n == 0 || y.len() != n {
        return Err(FdarError::InvalidDimension {
            parameter: "data/y",
            expected: "n > 0 and y.len() == n".to_string(),
            actual: format!("n={}, y.len()={}", n, y.len()),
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
    check_class_covariates(scalar_covariates, n)?;

    let class_indices: Vec<Vec<usize>> = (0..g)
        .map(|c| (0..n).filter(|&i| labels[i] == c).collect())
        .collect();

    let mut depth_scores = compute_class_depths(data, &class_indices, n);

    if let Some(cov) = scalar_covariates {
        blend_scalar_depths(&mut depth_scores, cov, &class_indices, n);
    }

    let all: Vec<usize> = (0..n).collect();
    let predicted = deepest_classes(data, scalar_covariates, &class_indices, &depth_scores, &all);

    let accuracy = compute_accuracy(&labels, &predicted);
    let confusion = confusion_matrix(&labels, &predicted, g);

    Ok(ClassifResult {
        predicted,
        probabilities: Some(depth_scores),
        accuracy,
        confusion,
        n_classes: g,
        ncomp: 0,
    })
}
