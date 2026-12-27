//! New curves observed at other points than the curves of a fit (GH #126).
//!
//! Functions that predict, project or monitor new curves need them at the points of the grid of the
//! fit. Without the grid of the new curves they can only compare the number of points, so curves from
//! another grid with the same number of points give wrong results without any sign of it. Three ways
//! to state the grid of the new curves:
//!
//! | Situation | Use |
//! |---|---|
//! | The function takes no `argvals`: FPC- and PLS-based models, function-on-function regression, joint FPCA | the method `predict_with_argvals`, `project_with_argvals` or `transform_with_argvals` of the fit |
//! | The function takes the `argvals` of the fit: elastic predictions, SPM monitoring, k-means, PEER; also elastic PCA tolerance regions and all explanations | [`FitGrid::curves_on_fit_grid`], then the function with its result and [`FitGrid::fit_argvals`]; [`MfSpmChart::curves_on_fit_grids`](crate::spm::MfSpmChart::curves_on_fit_grids) for charts of several variables |
//! | There is no fit that stores a grid: conformal functions, `predict_fregre_np`, shapelets, wavelets, [`MfpcaResult::project`](crate::spm::MfpcaResult::project) | [`curves_on_fit_grid`] with the grid of the training curves |
//! | [`predict_gmm`](crate::gmm::predict_gmm) | nothing: it projects the curves from their own grid onto the basis of the fit |
//!
//! All of them follow the same rules:
//!
//! - **Same grid**, up to rounding (`1e-9` of the range of the grid): the curves are used unchanged,
//!   and the result has the same bits as without `argvals`.
//! - **Another grid that covers the grid of the fit**: linear interpolation at the points of the fit.
//! - **A grid that does not cover it**: an error. There is no extrapolation.
//! - Curves and grids with NaN or infinite values and grids that do not increase are errors.
//!
//! # The unit grid
//!
//! Functions such as [`fregre_lm`](crate::scalar_on_function::fregre_lm) that take no `argvals` assume
//! the uniform grid on `[0, 1]`, and their fits store it. The true points are then unknown. A fit with
//! exactly this grid accepts only new curves that also range from 0 to 1. Any other range is an error,
//! even if it covers `[0, 1]`: with true points from 0 to 10, interpolation would compare the
//! first tenth of the new curves with all of the training curves. Fit again with the
//! `*_with_argvals` function. **This check cannot find** true grids from 0 to 1 with uneven points.
//!
//! # Accuracy
//!
//! Between two points of the new grid at distance `h`, linear interpolation of a smooth curve `x` is off
//! by at most `h² / 8 · max |x''|`; at the points of the new grid it is exact. The error of a prediction
//! `∫ β(t) x(t) dt` is at most that times `∫ |β(t)| dt`. So the new grid should be at
//! least as fine as the grid of the fit where the curves bend. It also follows:
//!
//! - Peaks and dips between two points of the new grid are lost, and so are those of a fine new grid
//!   between two points of the fit.
//! - Independent noise is averaged: halfway between two points its variance is half as large, and
//!   neighbouring values become correlated. **The SPE limits of a control chart are then too high.** In a
//!   simulation with 51 points and mostly noise in the residuals, 4.4 % of the in-control curves on the grid
//!   of the chart exceeded a 5 % limit, but none of the curves from the points halfway between (mean SPE
//!   0.19 instead of 0.39), nor from 51 uneven points. The alarm rate of T² stayed at 5 %. The same holds for
//!   other residual statistics such as those of [`spm_local_monitor`](crate::spm::spm_local_monitor). If
//!   the SPE matters, build the chart from curves that were interpolated in the same way.
//! - Elastic methods use the derivative, which is constant between two points of the new grid, so its error is
//!   of order `h`. Elastic regression, which gives a new curve the warp of the closest training curve, can also
//!   change to the warp of another curve.
//!
//! For another method, interpolate with [`spline_interpolate`](crate::helpers::spline_interpolate) or
//! smooth the curves, evaluate at the grid of the fit, and call the function without the new grid.

use std::borrow::Cow;

use crate::error::FdarError;
use crate::grid::{check_not_decreasing, unit_grid, validate_points};
use crate::helpers::{fdata_interpolate, InterpolationMethod};
use crate::matrix::FdMatrix;

/// Largest difference between equal grids as a fraction of the range.
const SAME_GRID_TOLERANCE: f64 = 1e-9;

/// New curves at the points of the grid of a fit.
///
/// Returns `new_data` unchanged if `new_argvals` is `fit_argvals` up to rounding, and otherwise the linear
/// interpolants of the curves at `fit_argvals`. See the [module documentation](self) for the
/// accuracy.
///
/// For a fit that implements [`FitGrid`], its method of the same name takes the grid from the fit.
///
/// # Arguments
/// * `new_data` - New curves (n_new x m_new)
/// * `new_argvals` - Evaluation points of the new curves (length m_new)
/// * `fit_argvals` - Evaluation points of the fit (length m)
///
/// # Returns
/// Matrix n_new x m.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if `new_argvals` does not have one point per column of `new_data`
/// or `fit_argvals` is empty.
/// [`FdarError::InvalidParameter`] if a value is NaN or infinite, `new_argvals` is not strictly
/// increasing, `fit_argvals` decreases, `new_argvals` does not cover `fit_argvals`, or `fit_argvals` is
/// the [unit grid](self#the-unit-grid) and `new_argvals` does not range from 0 to 1.
///
/// # Examples
///
/// ```
/// use fdars_core::fit_grid::curves_on_fit_grid;
/// use fdars_core::matrix::FdMatrix;
///
/// // One curve, x(t) = 2t, observed at three uneven points; the fit has four points.
/// let new = FdMatrix::from_column_major(vec![0.0, 2.0, 12.0], 1, 3).unwrap();
/// let x = curves_on_fit_grid(&new, &[0.0, 1.0, 6.0], &[0.0, 2.0, 4.0, 6.0]).unwrap();
/// assert_eq!(x.as_slice(), &[0.0, 4.0, 8.0, 12.0]);
///
/// // No extrapolation.
/// assert!(curves_on_fit_grid(&new, &[1.0, 2.0, 6.0], &[0.0, 2.0, 4.0, 6.0]).is_err());
/// ```
#[must_use = "the curves on the grid of the fit should not be discarded"]
pub fn curves_on_fit_grid(
    new_data: &FdMatrix,
    new_argvals: &[f64],
    fit_argvals: &[f64],
) -> Result<FdMatrix, FdarError> {
    on_grid(new_data, new_argvals, fit_argvals).map(Cow::into_owned)
}

/// Fits that store the evaluation points of their curves.
///
/// Together with [`curves_on_fit_grid`](Self::curves_on_fit_grid) every function that takes a fit and new
/// curves can be used for curves on another grid. See the [module documentation](self) for the rules
/// and the accuracy.
///
/// For function-on-function regression the grid is that of the predictor curves; for control charts of a
/// functional response it is that of the response.
///
/// # Examples
///
/// ```
/// use fdars_core::fit_grid::FitGrid;
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::spm::{spm_monitor, spm_phase1, SpmConfig};
///
/// let curves = |n: usize, first: usize, t: &[f64]| {
///     let mut x = FdMatrix::zeros(n, t.len());
///     for i in 0..n {
///         let u = (i + first) as f64;
///         for (j, t) in t.iter().enumerate() {
///             x[(i, j)] = (1.7 * u).sin() * (0.6 * t).sin() + (2.9 * u).cos() * (0.3 * t).cos();
///         }
///     }
///     x
/// };
/// let t: Vec<f64> = (0..=40).map(|j| 0.25 * j as f64).collect();
/// let mut config = SpmConfig::default();
/// config.ncomp = 2;
/// let chart = spm_phase1(&curves(40, 0, &t), &t, &config).unwrap();
///
/// // New curves with the same number of points, which are denser at the start.
/// let t_new: Vec<f64> = (0..=40).map(|j| 10.0 * (j as f64 / 40.0).powf(1.5)).collect();
/// let new = chart.curves_on_fit_grid(&curves(5, 100, &t_new), &t_new).unwrap();
/// let on_other_grid = spm_monitor(&chart, &new, chart.fit_argvals().unwrap()).unwrap();
///
/// // Nearly the statistics of the same curves observed on the grid of the chart.
/// let on_chart_grid = spm_monitor(&chart, &curves(5, 100, &t), &t).unwrap();
/// for (a, b) in on_other_grid.t2.iter().zip(&on_chart_grid.t2) {
///     assert!((a - b).abs() < 0.02);
/// }
/// ```
pub trait FitGrid {
    /// Evaluation points of the curves of the fit, or `None` if it does not know them because an older
    /// version saved it.
    fn fit_argvals(&self) -> Option<&[f64]>;

    /// New curves at the points of the grid of the fit: [`curves_on_fit_grid`] with
    /// [`fit_argvals`](Self::fit_argvals).
    ///
    /// # Errors
    ///
    /// As [`curves_on_fit_grid`], and [`FdarError::InvalidParameter`] if the fit does not know its grid.
    fn curves_on_fit_grid(
        &self,
        new_data: &FdMatrix,
        new_argvals: &[f64],
    ) -> Result<FdMatrix, FdarError> {
        on_known_grid(new_data, new_argvals, self.fit_argvals()).map(Cow::into_owned)
    }
}

/// [`curves_on_fit_grid`] that borrows curves on the grid of the fit, for a grid that may be unknown.
pub(crate) fn on_known_grid<'a>(
    new_data: &'a FdMatrix,
    new_argvals: &[f64],
    fit_argvals: Option<&[f64]>,
) -> Result<Cow<'a, FdMatrix>, FdarError> {
    match fit_argvals {
        Some(t) if !t.is_empty() => on_grid(new_data, new_argvals, t),
        _ => Err(FdarError::InvalidParameter {
            parameter: "fit",
            message:
                "does not know its grid (saved by an older version, or a model without argvals); \
                      fit again, or use fit_grid::curves_on_fit_grid with the grid of the training \
                      curves"
                    .to_string(),
        }),
    }
}

/// [`on_known_grid`] for one set of curves per grid of the fit.
pub(crate) fn sets_on_known_grids(
    new_data: &[&FdMatrix],
    new_argvals: &[&[f64]],
    fit_argvals: &[Option<&[f64]>],
) -> Result<Vec<FdMatrix>, FdarError> {
    let sets = fit_argvals.len();
    for (parameter, len) in [
        ("new_data", new_data.len()),
        ("new_argvals", new_argvals.len()),
    ] {
        if len != sets {
            return Err(FdarError::InvalidDimension {
                parameter,
                expected: format!("{sets} (one per functional variable of the fit)"),
                actual: len.to_string(),
            });
        }
    }
    let sets = new_data.iter().zip(new_argvals).zip(fit_argvals);
    sets.map(|((x, t), fit)| on_known_grid(x, t, *fit).map(Cow::into_owned))
        .collect()
}

fn on_grid<'a>(
    new_data: &'a FdMatrix,
    new_argvals: &[f64],
    fit_argvals: &[f64],
) -> Result<Cow<'a, FdMatrix>, FdarError> {
    let (n, m_new) = new_data.shape();
    if new_argvals.len() != m_new {
        return Err(FdarError::InvalidDimension {
            parameter: "new_argvals",
            expected: format!("{m_new} elements (one per column of new_data)"),
            actual: format!("{} elements", new_argvals.len()),
        });
    }
    if fit_argvals.is_empty() {
        return Err(FdarError::InvalidDimension {
            parameter: "fit_argvals",
            expected: "at least 1 point".to_string(),
            actual: "0 points".to_string(),
        });
    }
    check_not_decreasing(fit_argvals, "fit_argvals")?;
    check_finite_curves(new_data)?;
    if same_grid(new_argvals, fit_argvals) {
        return Ok(Cow::Borrowed(new_data));
    }
    validate_points(new_argvals, m_new, "new_argvals")?;
    check_covers(new_argvals, fit_argvals)?;
    if n == 0 {
        return Ok(Cow::Owned(FdMatrix::zeros(0, fit_argvals.len())));
    }
    let linear = InterpolationMethod::Linear;
    Ok(Cow::Owned(fdata_interpolate(
        new_data,
        new_argvals,
        fit_argvals,
        linear,
    )))
}

fn check_finite_curves(new_data: &FdMatrix) -> Result<(), FdarError> {
    let n = new_data.nrows();
    let values = new_data.as_slice();
    match values.iter().position(|v| !v.is_finite()) {
        None => Ok(()),
        Some(k) => Err(FdarError::InvalidParameter {
            parameter: "new_data",
            message: format!(
                "must be finite, got {} for curve {} at point {}",
                values[k],
                k % n,
                k / n
            ),
        }),
    }
}

/// Distance up to which points count as equal: a fraction of the range, but at least the rounding
/// error of the points themselves (time stamps far from zero).
pub(crate) fn tolerance(grid: &[f64]) -> f64 {
    let (first, last) = (grid[0], grid[grid.len() - 1]);
    let rounding = 2.0 * f64::EPSILON * first.abs().max(last.abs());
    SAME_GRID_TOLERANCE * (last - first) + rounding
}

fn same_grid(new: &[f64], fit: &[f64]) -> bool {
    let tol = tolerance(fit);
    new.len() == fit.len() && new.iter().zip(fit).all(|(a, b)| (a - b).abs() <= tol)
}

/// Require that the grid `new`, which is not `fit`, covers it, and that `fit` is not a unit grid that
/// stands for other points.
fn check_covers(new: &[f64], fit: &[f64]) -> Result<(), FdarError> {
    let tol = tolerance(fit);
    let range = |t: &[f64]| (t[0], t.last().copied().unwrap_or(t[0]));
    let ((a, b), (fit_a, fit_b)) = (range(new), range(fit));
    let covers = new.len() > 1 && a <= fit_a + tol && b >= fit_b - tol;
    let unit = fit.len() > 1 && same_grid(fit, &unit_grid(fit.len()));
    let same_range = (a - fit_a).abs() <= tol && (b - fit_b).abs() <= tol;
    if covers && (!unit || same_range) {
        return Ok(());
    }
    let mut message = if covers {
        format!("must range from {fit_a} to {fit_b} like the grid of the fit, got {a} to {b}")
    } else {
        format!(
            "must cover the grid of the fit from {fit_a} to {fit_b}, got {a} to {b}; there is no \
             extrapolation"
        )
    };
    if unit {
        message.push_str(
            ". The grid of the fit is the uniform grid on [0, 1], which functions without argvals \
             assume: if the training curves have other points, fit again with the *_with_argvals \
             function; if not, interpolate the new curves with fdata_interpolate_with_policy",
        );
    }
    Err(FdarError::InvalidParameter {
        parameter: "new_argvals",
        message,
    })
}

/// [`FitGrid`] for types with the grid in a field: `Vec` (always known) or `Option<Vec>`.
macro_rules! impl_fit_grid {
    ($($type:ty: |$fit:ident| $grid:expr;)*) => {$(
        impl FitGrid for $type {
            fn fit_argvals(&self) -> Option<&[f64]> {
                let $fit = self;
                $grid
            }
        }
    )*};
}

impl_fit_grid! {
    crate::regression::FpcaResult: |f| f.argvals.as_deref();
    crate::regression::PlsResult: |f| f.argvals.as_deref();
    crate::scalar_on_function::FregreLmResult: |f| Some(&f.argvals);
    crate::scalar_on_function::FunctionalLogisticResult: |f| Some(&f.argvals);
    crate::scalar_on_function::FregreRobustResult: |f| f.fpca.fit_argvals();
    crate::scalar_on_function::FunctionalGlmResult: |f| f.fpca.fit_argvals();
    crate::scalar_on_function::PlsRegressionResult: |f| f.pls.fit_argvals();
    crate::classification::ClassifFit: |f| (!f.argvals.is_empty()).then_some(&f.argvals[..]);
    crate::fof_regression::FofResult: |f| f.fpca_x.fit_argvals();
    crate::fof_regression::FofReResult: |f| f.fpca_x.fit_argvals();
    crate::peer::PeerResult: |f| f.argvals.as_deref();
    crate::peer::LocalPeerResult: |f| f.argvals.as_deref();
    crate::fts::FtsmResult: |f| f.argvals.as_deref();
    crate::clustering::KmeansResult: |f| Some(&f.argvals);
    crate::clustering::FuzzyCmeansResult: |f| Some(&f.argvals);
    crate::elastic_regression::ElasticRegressionResult: |f| Some(&f.argvals);
    crate::elastic_regression::ElasticLogisticResult: |f| f.argvals.as_deref();
    crate::elastic_regression::ElasticMultinomialResult:
        |f| f.class_models.first().and_then(FitGrid::fit_argvals);
    crate::elastic_regression::ElasticPcrResult: |f| Some(&f.argvals);
    crate::elastic_regression::ScalarOnShapeResult: |f| Some(&f.argvals);
    crate::jfpca_model::JfpcaModel: |f| Some(&f.argvals);
    crate::tolerance::ElasticPcaToleranceRegion: |f| Some(&f.argvals);
    crate::spm::SpmChart: |f| f.fpca.fit_argvals();
    crate::spm::LocalResidualChart: |f| f.spm.fit_argvals();
    crate::spm::ElasticSpmChart: |f| f.amplitude_chart.fit_argvals();
    crate::spm::FrccChart: |f| f.residual_fpca.fit_argvals();
    crate::spm::ProfileChart: |f| Some(&f.argvals);
}
