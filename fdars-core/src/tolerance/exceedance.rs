use super::{ConformalAnomalyResult, ToleranceBand};
use crate::error::FdarError;
use crate::matrix::FdMatrix;

// ─── Types ──────────────────────────────────────────────────────────────────

/// Side of the band on which a curve lies outside.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ExceedanceSide {
    /// The curve is above `upper`.
    Above,
    /// The curve is below `lower`.
    Below,
}

/// Configuration for [`band_exceedance_regions`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ExceedanceConfig {
    /// Minimal duration of a reported region (in `argvals` units, default `0.0`
    /// = keep all). Regions with `duration < min_duration` are dropped from
    /// [`CurveExceedance::regions`] and from the summaries derived from them;
    /// [`CurveExceedance::flagged`] is not affected.
    pub min_duration: f64,
}

impl Default for ExceedanceConfig {
    fn default() -> Self {
        Self { min_duration: 0.0 }
    }
}

/// A maximal interval where a curve lies strictly outside the band on one side.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ExceedanceRegion {
    /// Side of the band.
    pub side: ExceedanceSide,
    /// Start of the interval: the linearly interpolated crossing point, or
    /// `argvals[0]` when the curve is already outside at the first grid point.
    pub start: f64,
    /// End of the interval: the linearly interpolated crossing point, or the
    /// last grid point when the curve is still outside there.
    pub end: f64,
    /// `end − start`.
    pub duration: f64,
    /// Index of the first grid point strictly outside the band.
    pub start_idx: usize,
    /// Index of the last grid point strictly outside the band (inclusive).
    pub end_idx: usize,
    /// Maximal distance beyond the band limit (`y − upper` above,
    /// `lower − y` below), attained at a grid point (the excess is piecewise
    /// linear, so its maximum is at a grid point).
    pub max_deviation: f64,
    /// Grid location of [`max_deviation`](Self::max_deviation).
    pub max_deviation_t: f64,
    /// Maximal deviation in band half-widths: the largest
    /// `excess(t_j) / ((upper_j − lower_j) / 2)` over the grid points of the
    /// region (`+∞` where the band has zero width).
    pub max_deviation_bandwidths: f64,
    /// Area between the curve and the band limit over `[start, end]`
    /// (exact integral of the piecewise-linear excess).
    pub area: f64,
}

/// Exceedance description of one curve.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct CurveExceedance {
    /// Calibrated flag: the curve is strictly outside the band at least at one
    /// grid point (independent of [`ExceedanceConfig::min_duration`]). For a
    /// simultaneous band this is the decision whose family-wise false-alarm
    /// rate the band controls. [`ConformalAnomalyResult::exceedance_regions`]
    /// replaces it by the elastic conformal flag.
    pub flagged: bool,
    /// Regions retained after the minimal-duration filter, sorted by `start`.
    pub regions: Vec<ExceedanceRegion>,
    /// `true` when at least one region survives the filter.
    pub any_exceedance: bool,
    /// Sum of the durations of the retained regions.
    pub total_time_outside: f64,
    /// Total area outside over the retained regions.
    pub total_area: f64,
    /// Largest absolute deviation over the retained regions (`0.0` if none).
    pub max_deviation: f64,
}

/// Exceedance regions of every curve of a sample.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct BandExceedanceResult {
    /// One entry per row of the data.
    pub curves: Vec<CurveExceedance>,
    /// Number of flagged curves.
    pub n_flagged: usize,
    /// Number of curves with at least one retained region.
    pub n_with_regions: usize,
}

// ─── Public API ─────────────────────────────────────────────────────────────

/// Maximal intervals where each curve lies outside a pointwise band.
///
/// See [Details](#details) below for the definitions. A curve value equal
/// to a band limit counts as inside. Above- and below-regions are computed
/// independently (they cannot overlap because `lower ≤ upper`); a curve that
/// crosses the whole band between two grid points yields two adjacent regions.
///
/// # Arguments
/// * `data` — curves (`n × m`), rows are curves
/// * `argvals` — strictly increasing evaluation points (length `m`)
/// * `lower`, `upper` — band limits (length `m`, `lower ≤ upper`)
/// * `config` — [`ExceedanceConfig`]
///
/// # Errors
/// [`FdarError::InvalidDimension`] if `m == 0` or lengths disagree;
/// [`FdarError::InvalidParameter`] for non-finite values in `data`, `argvals`
/// or the band, non-increasing `argvals`, `lower > upper` somewhere, or a
/// negative / non-finite `min_duration`.
///
/// # Example
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::tolerance::{band_exceedance_regions, ExceedanceConfig};
///
/// let t = [0.0, 1.0, 2.0];
/// let data = FdMatrix::from_column_major(vec![0.0, 2.0, 0.0], 1, 3).unwrap();
/// let mut cfg = ExceedanceConfig::default();
/// cfg.min_duration = 1.5; // the spike lasts 1.0 → filtered, but still flagged
/// let res = band_exceedance_regions(&data, &t, &[-1.0; 3], &[1.0; 3], &cfg).unwrap();
/// assert!(res.curves[0].flagged);
/// assert!(!res.curves[0].any_exceedance);
/// ```
///
/// # Details
///
/// Exceedance regions: where, how long and how far each curve leaves a band.
///
/// A simultaneous band (e.g. [`conformal_prediction_band`] with
/// [`NonConformityScore::SupNorm`]) gives a calibrated family-wise verdict per
/// curve: the curve is flagged when it leaves the band anywhere. This module
/// adds the *descriptive* part — the maximal intervals of the domain where a
/// curve lies outside a pointwise `[lower, upper]` pair:
///
/// * start / end of each interval, with linear interpolation of the crossing
///   points between grid points (the curve and both band limits are treated as
///   piecewise linear in `t`),
/// * duration, side ([`ExceedanceSide::Above`] / [`ExceedanceSide::Below`]),
/// * maximal deviation beyond the band (absolute, and in band half-widths
///   `(upper − lower) / 2` at that `t`),
/// * area outside the band (exact integral of the piecewise-linear excess),
/// * a per-curve summary (any exceedance, total time outside) and a
///   minimal-duration filter.
///
/// The calibrated flag is [`CurveExceedance::flagged`]: the curve is outside
/// the band at at least one grid point, irrespective of the duration filter.
/// For a sup-norm conformal band this is exactly the conformal decision and
/// keeps the band's family-wise false-alarm rate; the regions and the filter
/// are descriptive only.
///
/// # Entry points
///
/// * [`band_exceedance_regions`] — any pointwise `lower` / `upper` pair.
/// * [`ToleranceBand::exceedance_regions`] — any band of this module
///   ([`conformal_prediction_band`], [`fpca_tolerance_band`],
///   [`scb_mean_degras`], [`elastic_tolerance_band`] (aligned space),
///   [`exponential_family_tolerance_band`]).
/// * [`ConformalAnomalyResult::exceedance_regions`] — localise the curves of an
///   [`elastic_conformal_anomaly`] run in a band; the flag is the elastic
///   conformal decision.
///
/// # Example
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::tolerance::{band_exceedance_regions, ExceedanceConfig, ExceedanceSide};
///
/// let t = [0.0, 1.0, 2.0, 3.0, 4.0];
/// let lower = [-1.0; 5];
/// let upper = [1.0; 5];
/// // One curve with a dip to -3 at t = 2.
/// let data = FdMatrix::from_column_major(vec![0.0, 0.0, -3.0, 0.0, 0.0], 1, 5).unwrap();
/// let res = band_exceedance_regions(&data, &t, &lower, &upper, &ExceedanceConfig::default())
///     .unwrap();
/// let c = &res.curves[0];
/// assert!(c.flagged && c.any_exceedance);
/// let r = &c.regions[0];
/// assert_eq!(r.side, ExceedanceSide::Below);
/// // Crossings of y = -1 on the segments 0 → -3: t = 1 + 1/3 and t = 3 - 1/3.
/// assert!((r.start - 4.0 / 3.0).abs() < 1e-12 && (r.end - 8.0 / 3.0).abs() < 1e-12);
/// assert!((r.max_deviation - 2.0).abs() < 1e-12);
/// assert!((r.max_deviation_bandwidths - 2.0).abs() < 1e-12); // half-width 1
/// assert!((r.area - 4.0 / 3.0).abs() < 1e-12); // triangle: base 4/3, height 2
/// ```
///
/// [`conformal_prediction_band`]: super::conformal_prediction_band
/// [`fpca_tolerance_band`]: super::fpca_tolerance_band
/// [`scb_mean_degras`]: super::scb_mean_degras
/// [`elastic_tolerance_band`]: super::elastic_tolerance_band
/// [`exponential_family_tolerance_band`]: super::exponential_family_tolerance_band
/// [`elastic_conformal_anomaly`]: super::elastic_conformal_anomaly
/// [`NonConformityScore::SupNorm`]: super::NonConformityScore::SupNorm
#[must_use = "computes per-curve exceedance regions; use the result"]
pub fn band_exceedance_regions(
    data: &FdMatrix,
    argvals: &[f64],
    lower: &[f64],
    upper: &[f64],
    config: &ExceedanceConfig,
) -> Result<BandExceedanceResult, FdarError> {
    validate_inputs(data, argvals, lower, upper, config)?;
    let (n, _) = data.shape();
    let half_width: Vec<f64> = lower
        .iter()
        .zip(upper)
        .map(|(&l, &u)| (u - l) / 2.0)
        .collect();
    let curves: Vec<CurveExceedance> = (0..n)
        .map(|i| {
            let y = data.row(i);
            curve_exceedance(&y, argvals, lower, upper, &half_width, config.min_duration)
        })
        .collect();
    let n_flagged = curves.iter().filter(|c| c.flagged).count();
    let n_with_regions = curves.iter().filter(|c| c.any_exceedance).count();
    Ok(BandExceedanceResult {
        curves,
        n_flagged,
        n_with_regions,
    })
}

impl ToleranceBand {
    /// Exceedance regions of `data` with respect to this band
    /// (`lower` / `upper`); see [`band_exceedance_regions`].
    ///
    /// Works for every band of [`crate::tolerance`]. For
    /// [`elastic_tolerance_band`](super::elastic_tolerance_band) the band lives
    /// in the aligned space, so pass aligned curves.
    ///
    /// # Errors
    /// As [`band_exceedance_regions`].
    ///
    /// # Example
    /// ```
    /// use fdars_core::simulation::{sim_fundata, EFunType, EValType};
    /// use fdars_core::tolerance::{conformal_prediction_band, ExceedanceConfig, NonConformityScore};
    ///
    /// let t: Vec<f64> = (0..50).map(|i| i as f64 / 49.0).collect();
    /// let data = sim_fundata(40, &t, 5, EFunType::Fourier, EValType::Exponential, Some(42));
    /// let band = conformal_prediction_band(&data, 0.5, 0.9, NonConformityScore::SupNorm, 1)
    ///     .unwrap();
    /// let res = band.exceedance_regions(&data, &t, &ExceedanceConfig::default()).unwrap();
    /// assert_eq!(res.curves.len(), 40);
    /// ```
    #[must_use = "computes per-curve exceedance regions; use the result"]
    pub fn exceedance_regions(
        &self,
        data: &FdMatrix,
        argvals: &[f64],
        config: &ExceedanceConfig,
    ) -> Result<BandExceedanceResult, FdarError> {
        band_exceedance_regions(data, argvals, &self.lower, &self.upper, config)
    }
}

impl ConformalAnomalyResult {
    /// Localise the test curves of an
    /// [`elastic_conformal_anomaly`](super::elastic_conformal_anomaly) run in a
    /// pointwise band.
    ///
    /// The elastic score has no pointwise interpretation, so the regions come
    /// from `band` (e.g. a [`conformal_prediction_band`](super::conformal_prediction_band)
    /// fitted on the calibration curves), while [`CurveExceedance::flagged`] is
    /// set to the calibrated elastic conformal flag `self.flags[i]`
    /// (`n_flagged` is recomputed accordingly). `test` must be the matrix
    /// passed to `elastic_conformal_anomaly`.
    ///
    /// # Errors
    /// As [`band_exceedance_regions`]; [`FdarError::InvalidDimension`] if
    /// `test` has a different number of rows than `self.flags`.
    ///
    /// # Example
    /// ```
    /// use fdars_core::simulation::{sim_fundata, EFunType, EValType};
    /// use fdars_core::tolerance::{
    ///     conformal_prediction_band, elastic_conformal_anomaly, ConformalAnomalyConfig,
    ///     ExceedanceConfig, NonConformityScore,
    /// };
    ///
    /// let t: Vec<f64> = (0..30).map(|i| i as f64 / 29.0).collect();
    /// let cal = sim_fundata(20, &t, 3, EFunType::Fourier, EValType::Exponential, Some(1));
    /// let test = sim_fundata(4, &t, 3, EFunType::Fourier, EValType::Exponential, Some(2));
    /// let anomaly = elastic_conformal_anomaly(&cal, &test, &t, &ConformalAnomalyConfig::default())
    ///     .unwrap();
    /// let band = conformal_prediction_band(&cal, 0.5, 0.9, NonConformityScore::SupNorm, 1)
    ///     .unwrap();
    /// let res = anomaly
    ///     .exceedance_regions(&test, &t, &band.lower, &band.upper, &ExceedanceConfig::default())
    ///     .unwrap();
    /// for (c, &f) in res.curves.iter().zip(&anomaly.flags) {
    ///     assert_eq!(c.flagged, f);
    /// }
    /// ```
    #[must_use = "computes per-curve exceedance regions; use the result"]
    pub fn exceedance_regions(
        &self,
        test: &FdMatrix,
        argvals: &[f64],
        lower: &[f64],
        upper: &[f64],
        config: &ExceedanceConfig,
    ) -> Result<BandExceedanceResult, FdarError> {
        if test.nrows() != self.flags.len() {
            return Err(FdarError::InvalidDimension {
                parameter: "test",
                expected: format!("{} rows (number of scored test curves)", self.flags.len()),
                actual: format!("{}", test.nrows()),
            });
        }
        let mut res = band_exceedance_regions(test, argvals, lower, upper, config)?;
        for (c, &f) in res.curves.iter_mut().zip(&self.flags) {
            c.flagged = f;
        }
        res.n_flagged = self.flags.iter().filter(|&&f| f).count();
        Ok(res)
    }
}

// ─── Internals ──────────────────────────────────────────────────────────────

fn validate_inputs(
    data: &FdMatrix,
    argvals: &[f64],
    lower: &[f64],
    upper: &[f64],
    config: &ExceedanceConfig,
) -> Result<(), FdarError> {
    let m = argvals.len();
    if m == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "argvals",
            expected: "at least 1 evaluation point".to_string(),
            actual: "0".to_string(),
        });
    }
    for (name, len) in [
        ("data", data.ncols()),
        ("lower", lower.len()),
        ("upper", upper.len()),
    ] {
        if len != m {
            return Err(FdarError::InvalidDimension {
                parameter: name,
                expected: format!("{m} (argvals.len())"),
                actual: format!("{len}"),
            });
        }
    }
    let finite = |name: &'static str, v: &[f64]| -> Result<(), FdarError> {
        if v.iter().all(|x| x.is_finite()) {
            Ok(())
        } else {
            Err(FdarError::InvalidParameter {
                parameter: name,
                message: "contains NaN or infinite values".to_string(),
            })
        }
    };
    finite("argvals", argvals)?;
    finite("lower", lower)?;
    finite("upper", upper)?;
    finite("data", data.as_slice())?;
    if argvals.windows(2).any(|w| w[1] <= w[0]) {
        return Err(FdarError::InvalidParameter {
            parameter: "argvals",
            message: "must be strictly increasing".to_string(),
        });
    }
    if let Some(j) = (0..m).find(|&j| lower[j] > upper[j]) {
        return Err(FdarError::InvalidParameter {
            parameter: "lower",
            message: format!("lower > upper at index {j} ({} > {})", lower[j], upper[j]),
        });
    }
    if !(config.min_duration.is_finite() && config.min_duration >= 0.0) {
        return Err(FdarError::InvalidParameter {
            parameter: "config.min_duration",
            message: format!("must be finite and >= 0, got {}", config.min_duration),
        });
    }
    Ok(())
}

/// Exceedance summary of a single curve.
fn curve_exceedance(
    y: &[f64],
    t: &[f64],
    lower: &[f64],
    upper: &[f64],
    half_width: &[f64],
    min_duration: f64,
) -> CurveExceedance {
    let excess_above: Vec<f64> = y.iter().zip(upper).map(|(&v, &u)| v - u).collect();
    let excess_below: Vec<f64> = y.iter().zip(lower).map(|(&v, &l)| l - v).collect();
    let flagged = excess_above.iter().chain(&excess_below).any(|&e| e > 0.0);

    let mut regions = side_regions(&excess_above, t, half_width, ExceedanceSide::Above);
    regions.extend(side_regions(
        &excess_below,
        t,
        half_width,
        ExceedanceSide::Below,
    ));
    regions.retain(|r| r.duration >= min_duration);
    regions.sort_by(|a, b| a.start.total_cmp(&b.start));

    let total_time_outside = regions.iter().map(|r| r.duration).sum();
    let total_area = regions.iter().map(|r| r.area).sum();
    let max_deviation = regions
        .iter()
        .map(|r| r.max_deviation)
        .fold(0.0_f64, f64::max);
    CurveExceedance {
        flagged,
        any_exceedance: !regions.is_empty(),
        regions,
        total_time_outside,
        total_area,
        max_deviation,
    }
}

/// Maximal runs of strictly positive excess `e` (one side of the band).
fn side_regions(
    e: &[f64],
    t: &[f64],
    half_width: &[f64],
    side: ExceedanceSide,
) -> Vec<ExceedanceRegion> {
    let m = e.len();
    let mut out = Vec::new();
    let mut j = 0;
    while j < m {
        if e[j] <= 0.0 {
            j += 1;
            continue;
        }
        let a = j;
        while j + 1 < m && e[j + 1] > 0.0 {
            j += 1;
        }
        out.push(build_region(e, t, half_width, side, a, j));
        j += 1;
    }
    out
}

/// Zero of the linear interpolant of `e` between grid points `j` and `j + 1`
/// (requires `e[j]` and `e[j + 1]` of opposite sign / one of them zero).
fn crossing(e: &[f64], t: &[f64], j: usize) -> f64 {
    let (e0, e1) = (e[j], e[j + 1]);
    t[j] + (t[j + 1] - t[j]) * e0 / (e0 - e1)
}

/// Region for the run `a..=b` of positive excess.
fn build_region(
    e: &[f64],
    t: &[f64],
    half_width: &[f64],
    side: ExceedanceSide,
    a: usize,
    b: usize,
) -> ExceedanceRegion {
    let m = e.len();
    let start = if a == 0 { t[0] } else { crossing(e, t, a - 1) };
    let end = if b + 1 == m {
        t[m - 1]
    } else {
        crossing(e, t, b)
    };

    // Area: entry triangle + trapezoids inside the run + exit triangle.
    let mut area = 0.0;
    if a > 0 {
        area += 0.5 * e[a] * (t[a] - start);
    }
    for k in a..b {
        area += 0.5 * (e[k] + e[k + 1]) * (t[k + 1] - t[k]);
    }
    if b + 1 < m {
        area += 0.5 * e[b] * (end - t[b]);
    }

    let mut max_dev = f64::NEG_INFINITY;
    let mut max_t = t[a];
    let mut max_bw = f64::NEG_INFINITY;
    for k in a..=b {
        if e[k] > max_dev {
            max_dev = e[k];
            max_t = t[k];
        }
        let bw = if half_width[k] > 0.0 {
            e[k] / half_width[k]
        } else {
            f64::INFINITY
        };
        max_bw = max_bw.max(bw);
    }

    ExceedanceRegion {
        side,
        start,
        end,
        duration: end - start,
        start_idx: a,
        end_idx: b,
        max_deviation: max_dev,
        max_deviation_t: max_t,
        max_deviation_bandwidths: max_bw,
        area,
    }
}
