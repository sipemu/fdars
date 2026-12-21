//! Dai–Genton (2018) magnitude–shape (MS) plot: directional outlyingness.
//!
//! Implements the univariate MS-plot of Dai, W. & Genton, M. G. (2018),
//! *Multivariate functional data visualization and outlier detection*,
//! Journal of Computational and Graphical Statistics 27(4), 923–934:
//!
//! * directional outlyingness `O_i(t) = (X_i(t) − med(t)) / MAD(t)` with the
//!   pointwise median and the normal-consistent MAD (`1.4826 · median|X − med|`,
//!   R's `mad` default);
//! * mean directional outlyingness `MO_i = mean_t O_i(t)` (magnitude) and
//!   variation of directional outlyingness `VO_i = mean_t (O_i(t) − MO_i)²` (shape);
//! * squared robust Mahalanobis distance of `(MO_i, VO_i)` from the raw minimum
//!   covariance determinant (MCD) estimate and the Hardin & Rocke (2005)
//!   F approximation of its distribution for the cutoff.
//!
//! This is unrelated to [`magnitude_shape_outlyingness`](super::magnitude_shape_outlyingness),
//! which decomposes outlyingness into `1 − MBD` and a direction distance.

use crate::error::FdarError;
use crate::matrix::FdMatrix;
use rand::prelude::*;

/// Normal-consistency constant of the MAD (R's `mad` default `constant = 1.4826`).
const MAD_CONSTANT: f64 = 1.4826;
/// Dimension of the `(MO, VO)` point cloud of univariate functional data.
const P: f64 = 2.0;
/// Use every 3-point elemental start when there are at most this many of them
/// (the threshold of `MASS::cov.rob(nsamp = "best")`).
const MAX_EXHAUSTIVE_STARTS: usize = 5000;
/// Number of best candidates refined to convergence (FAST-MCD).
const N_REFINE: usize = 10;
/// Maximum number of concentration steps per refined candidate.
const MAX_CSTEPS: usize = 100;

/// Configuration for [`ms_outlyingness`].
///
/// Construct via `MsOutlyingnessConfig::default()`, then assign the fields you need. This struct
/// is `#[non_exhaustive]`, so external crates cannot build it with a struct literal — not even
/// functional-update `..Default::default()` form.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MsOutlyingnessConfig {
    /// Quantile of the F approximation used as cutoff. Default `0.993` (Dai & Genton 2018).
    pub quantile: f64,
    /// Number of random 3-point starts of the MCD search when the number of all
    /// 3-point subsets exceeds 5000 (`n > 32`). Default `500`.
    pub n_starts: usize,
    /// Seed of the random MCD starts (unused when all starts are enumerated). Default `42`.
    pub seed: u64,
}

impl Default for MsOutlyingnessConfig {
    fn default() -> Self {
        Self {
            quantile: 0.993,
            n_starts: 500,
            seed: 42,
        }
    }
}

/// Result of [`ms_outlyingness`] (Dai–Genton MS-plot).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct MsOutlyingnessResult {
    /// Mean directional outlyingness `MO_i` (signed magnitude outlyingness), length n.
    pub mean_outlyingness: Vec<f64>,
    /// Variation of directional outlyingness `VO_i` (shape outlyingness), length n.
    /// Uses the `1/m` divisor of the paper; `fdaoutlier::dir_out` reports
    /// `VO · m / (m − 1)` (R's `var`).
    pub var_outlyingness: Vec<f64>,
    /// Squared robust Mahalanobis distance of `(MO_i, VO_i)` w.r.t. the raw MCD
    /// center and covariance ([`mcd_center`](Self::mcd_center), [`mcd_cov`](Self::mcd_cov)).
    pub distance: Vec<f64>,
    /// Cutoff on the `distance` scale:
    /// `F_{2, ν}(quantile) · 2·ν_m / (c · ν)` with `ν = ν_m − 1` (Hardin & Rocke 2005).
    pub cutoff: f64,
    /// Row indices with `distance > cutoff` (ascending).
    pub outliers: Vec<usize>,
    /// Indices of the `h = ⌊(n + 3)/2⌋` points of the MCD subset (ascending).
    pub mcd_subset: Vec<usize>,
    /// Raw MCD center: mean of `(MO, VO)` over the MCD subset.
    pub mcd_center: [f64; 2],
    /// Raw MCD covariance: sample covariance (divisor `h − 1`) of the MCD subset,
    /// without consistency correction (the correction is part of the cutoff).
    pub mcd_cov: [[f64; 2]; 2],
    /// MCD consistency factor `c = (h/n) / P(χ²₄ ≤ χ²₂,h/n)`.
    pub consistency_factor: f64,
    /// Hardin–Rocke Wishart degrees of freedom `ν_m` (asymptotic formula with the
    /// small-sample correction `exp(0.725 − 0.00663·p − 0.078·ln n)`).
    pub wishart_df: f64,
}

/// Dai & Genton (2018) MS-plot: directional outlyingness `(MO, VO)` with a robust
/// Mahalanobis-distance outlier rule.
///
/// For each time point `t_j` the pointwise median `med_j` and the normal-consistent
/// `MAD_j = 1.4826 · median_i |X_ij − med_j|` are computed and
/// `O_ij = (X_ij − med_j) / MAD_j`. Then
/// `MO_i = (1/m) Σ_j O_ij` (signed magnitude: a shifted curve has large `|MO|`) and
/// `VO_i = (1/m) Σ_j (O_ij − MO_i)²` (shape: an oscillating, flipped or otherwise
/// differently shaped curve has large `VO`). Time points with `MAD_j = 0` (e.g. all
/// curves pass through the same value) carry no information and are skipped; `m`
/// then counts the remaining points.
///
/// The points `Y_i = (MO_i, VO_i)` are screened with the squared robust Mahalanobis
/// distance `d_i = (Y_i − μ*)ᵀ S*⁻¹ (Y_i − μ*)`, where `(μ*, S*)` is the raw minimum
/// covariance determinant estimate on `h = ⌊(n + 3)/2⌋` points. Following Dai & Genton
/// (who use Hardin & Rocke 2005), `c (ν_m − 1) / (2 ν_m) · d_i ~ F(2, ν_m − 1)` and a
/// curve is flagged when `d_i` exceeds the `quantile` (default 0.993) of that
/// approximation ([`MsOutlyingnessResult::cutoff`]).
///
/// **MCD computation.** No MCD routine existed in the crate; this uses the FAST-MCD
/// scheme of Rousseeuw & Van Driessen (1999) without the partitioning step: starts
/// from 3-point elemental subsets — all of them when there are at most 5000
/// (`n ≤ 32`, deterministic), otherwise `n_starts` random ones drawn with `seed` —
/// two concentration steps per start, then the 10 best candidates are iterated to
/// convergence. The consistency factor `c` is computed exactly (closed-form χ²
/// CDFs), not by simulation.
///
/// **Differences from R `fdaoutlier::msplot` (0.2.1):** `MO` is identical and `VO`
/// differs by the factor `(m − 1)/m` (`var` divisor); `fdaoutlier` computes the
/// distance with `MASS::cov.rob`'s *reweighted* MCD covariance and a cutoff from
/// simulated tables, so its distances, cutoff and flags differ from the
/// paper's raw-MCD + F-approximation rule used here. `(MO, VO)` is not Gaussian
/// (`VO` is right-skewed), so on small samples the F rule can flag some
/// regular curves with large `VO`; inspect `distance` rather than relying on the
/// flags alone.
///
/// Unlike [`magnitude_shape_outlyingness`](super::magnitude_shape_outlyingness), a pure
/// level shift scores high only in `|MO|`, not in `VO`, and an oscillating curve scores
/// high in `VO`.
///
/// # Arguments
/// * `data` — Functional data (n × m), finite, `n ≥ 4`, `m ≥ 2`, observed on a common grid
///   (equally spaced grid assumed: all time points get the same weight).
/// * `config` — [`MsOutlyingnessConfig`] (cutoff quantile and MCD search).
///
/// # Errors
/// * [`FdarError::InvalidDimension`] — `n < 4` or `m < 2`.
/// * [`FdarError::InvalidParameter`] — non-finite data, `quantile ∉ (0, 1)` or
///   `n_starts == 0`.
/// * [`FdarError::ComputationFailed`] — every time point has `MAD = 0`, or more than
///   half of the `(MO, VO)` points lie on a line (MCD exact fit; the robust distance is
///   undefined).
///
/// # Examples
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::outliers::{ms_outlyingness, MsOutlyingnessConfig};
/// use std::f64::consts::PI;
///
/// let (n, m) = (30, 60);
/// let t: Vec<f64> = (0..m).map(|j| j as f64 / (m - 1) as f64).collect();
/// let mut data = FdMatrix::zeros(n, m);
/// for i in 0..n {
///     let level = 0.3 * ((i as f64) * 1.7).sin();
///     for j in 0..m {
///         let noise = 0.05 * ((i * 31 + j * 17) as f64).sin();
///         data[(i, j)] = (2.0 * PI * t[j]).sin() + level + noise;
///     }
/// }
/// for j in 0..m {
///     data[(0, j)] = (2.0 * PI * t[j]).sin() + 0.6 * (12.0 * PI * t[j]).sin(); // shape outlier
/// }
/// let res = ms_outlyingness(&data, MsOutlyingnessConfig::default()).unwrap();
/// let top_vo = (0..n)
///     .max_by(|&a, &b| res.var_outlyingness[a].total_cmp(&res.var_outlyingness[b]))
///     .unwrap();
/// assert_eq!(top_vo, 0);
/// assert!(res.outliers.contains(&0));
/// ```
#[must_use = "outlier detection results should not be discarded"]
pub fn ms_outlyingness(
    data: &FdMatrix,
    config: MsOutlyingnessConfig,
) -> Result<MsOutlyingnessResult, FdarError> {
    validate_ms_inputs(data, &config)?;
    let n = data.nrows();
    let (mean_outlyingness, var_outlyingness) = directional_outlyingness(data)?;
    let points: Vec<[f64; 2]> = mean_outlyingness
        .iter()
        .zip(&var_outlyingness)
        .map(|(&mo, &vo)| [mo, vo])
        .collect();

    let h = (n + 3) / 2;
    let mcd = fast_mcd_2d(&points, h, &config).ok_or_else(|| FdarError::ComputationFailed {
        operation: "ms_outlyingness",
        detail: "MCD exact fit: more than half of the (MO, VO) points lie on a line, \
                 so the robust Mahalanobis distance is undefined"
            .to_string(),
    })?;

    let distance: Vec<f64> = points
        .iter()
        .map(|y| mahalanobis_sq(y, &mcd.center, &mcd.inv))
        .collect();
    let (consistency_factor, wishart_df) = hardin_rocke_factors(n);
    let cutoff = f_cutoff(config.quantile, consistency_factor, wishart_df);
    let outliers = (0..n).filter(|&i| distance[i] > cutoff).collect();

    Ok(MsOutlyingnessResult {
        mean_outlyingness,
        var_outlyingness,
        distance,
        cutoff,
        outliers,
        mcd_subset: mcd.subset,
        mcd_center: mcd.center,
        mcd_cov: mcd.cov,
        consistency_factor,
        wishart_df,
    })
}

/// Entry checks of [`ms_outlyingness`].
fn validate_ms_inputs(data: &FdMatrix, config: &MsOutlyingnessConfig) -> Result<(), FdarError> {
    let (n, m) = data.shape();
    if n < 4 || m < 2 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "at least 4 rows and 2 columns".to_string(),
            actual: format!("{n} rows, {m} columns"),
        });
    }
    if let Some(k) = data.as_slice().iter().position(|v| !v.is_finite()) {
        return Err(FdarError::InvalidParameter {
            parameter: "data",
            message: format!("value at row {}, column {} is not finite", k % n, k / n),
        });
    }
    if !(config.quantile > 0.0 && config.quantile < 1.0) {
        return Err(FdarError::InvalidParameter {
            parameter: "quantile",
            message: format!("must lie in (0, 1), got {}", config.quantile),
        });
    }
    if config.n_starts == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "n_starts",
            message: "must be at least 1".to_string(),
        });
    }
    Ok(())
}

/// Median of a slice (mean of the two middle values for even length).
fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let k = values.len();
    if k % 2 == 1 {
        values[k / 2]
    } else {
        0.5 * (values[k / 2 - 1] + values[k / 2])
    }
}

/// `(MO, VO)` per curve; time points with zero (or non-finite) MAD are skipped.
fn directional_outlyingness(data: &FdMatrix) -> Result<(Vec<f64>, Vec<f64>), FdarError> {
    let (n, m) = data.shape();
    let mut o_cols: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut buf = vec![0.0; n];
    for j in 0..m {
        let col = data.column(j);
        buf.copy_from_slice(col);
        let med = median(&mut buf);
        for (b, &x) in buf.iter_mut().zip(col) {
            *b = (x - med).abs();
        }
        let mad = MAD_CONSTANT * median(&mut buf);
        if mad > 0.0 && mad.is_finite() {
            o_cols.push(col.iter().map(|&x| (x - med) / mad).collect());
        }
    }
    if o_cols.is_empty() {
        return Err(FdarError::ComputationFailed {
            operation: "ms_outlyingness",
            detail: "the pointwise MAD is zero at every time point".to_string(),
        });
    }
    let mv = o_cols.len() as f64;
    let mo: Vec<f64> = (0..n)
        .map(|i| o_cols.iter().map(|c| c[i]).sum::<f64>() / mv)
        .collect();
    let vo: Vec<f64> = (0..n)
        .map(|i| {
            o_cols
                .iter()
                .map(|c| (c[i] - mo[i]) * (c[i] - mo[i]))
                .sum::<f64>()
                / mv
        })
        .collect();
    Ok((mo, vo))
}

/// A candidate MCD subset with its mean, covariance (divisor `len − 1`), inverse and determinant.
#[derive(Debug, Clone)]
struct McdFit {
    subset: Vec<usize>,
    center: [f64; 2],
    cov: [[f64; 2]; 2],
    inv: [[f64; 2]; 2],
    det: f64,
}

/// Mean and sample covariance of `points[idx]`; `None` if (numerically) singular.
fn subset_fit(points: &[[f64; 2]], mut idx: Vec<usize>) -> Option<McdFit> {
    idx.sort_unstable();
    let k = idx.len() as f64;
    let mut center = [0.0; 2];
    for &i in &idx {
        center[0] += points[i][0];
        center[1] += points[i][1];
    }
    center[0] /= k;
    center[1] /= k;
    let (mut s00, mut s01, mut s11) = (0.0, 0.0, 0.0);
    for &i in &idx {
        let (a, b) = (points[i][0] - center[0], points[i][1] - center[1]);
        s00 += a * a;
        s01 += a * b;
        s11 += b * b;
    }
    let (s00, s01, s11) = (s00 / (k - 1.0), s01 / (k - 1.0), s11 / (k - 1.0));
    let det = s00 * s11 - s01 * s01;
    // Relative singularity test (scale-invariant).
    // `is_nan` also rejects a NaN determinant.
    if det.is_nan() || det <= 1e-12 * s00 * s11 || s00 <= 0.0 || s11 <= 0.0 {
        return None;
    }
    let inv = [[s11 / det, -s01 / det], [-s01 / det, s00 / det]];
    Some(McdFit {
        subset: idx,
        center,
        cov: [[s00, s01], [s01, s11]],
        inv,
        det,
    })
}

/// Squared Mahalanobis distance of `y` given a center and an inverse covariance.
fn mahalanobis_sq(y: &[f64; 2], center: &[f64; 2], inv: &[[f64; 2]; 2]) -> f64 {
    let (a, b) = (y[0] - center[0], y[1] - center[1]);
    a * a * inv[0][0] + 2.0 * a * b * inv[0][1] + b * b * inv[1][1]
}

/// One concentration step: the `h` points closest to `fit` (ties broken by index).
fn c_step(points: &[[f64; 2]], fit: &McdFit, h: usize) -> Option<McdFit> {
    let mut order: Vec<(f64, usize)> = points
        .iter()
        .enumerate()
        .map(|(i, y)| (mahalanobis_sq(y, &fit.center, &fit.inv), i))
        .collect();
    order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    subset_fit(points, order[..h].iter().map(|&(_, i)| i).collect())
}

/// Run up to `steps` concentration steps; stops when the determinant no longer decreases.
fn concentrate(points: &[[f64; 2]], mut fit: McdFit, h: usize, steps: usize) -> Option<McdFit> {
    for _ in 0..steps {
        let next = c_step(points, &fit, h)?;
        let done = next.subset == fit.subset || next.det >= fit.det;
        if next.det <= fit.det {
            fit = next;
        }
        if done {
            break;
        }
    }
    Some(fit)
}

/// 3-point elemental starts: all of them for small `n`, else `n_starts` random ones.
fn elemental_starts(n: usize, config: &MsOutlyingnessConfig) -> Vec<[usize; 3]> {
    let total = n * (n - 1) * (n - 2) / 6;
    if total <= MAX_EXHAUSTIVE_STARTS {
        let mut out = Vec::with_capacity(total);
        for a in 0..n {
            for b in a + 1..n {
                for c in b + 1..n {
                    out.push([a, b, c]);
                }
            }
        }
        return out;
    }
    let mut rng = StdRng::seed_from_u64(config.seed);
    (0..config.n_starts)
        .map(|_| {
            let s = rand::seq::index::sample(&mut rng, n, 3);
            [s.index(0), s.index(1), s.index(2)]
        })
        .collect()
}

/// FAST-MCD (without partitioning) for 2-D points; `None` on exact fit.
fn fast_mcd_2d(points: &[[f64; 2]], h: usize, config: &MsOutlyingnessConfig) -> Option<McdFit> {
    let n = points.len();
    let mut candidates: Vec<McdFit> = elemental_starts(n, config)
        .into_iter()
        .filter_map(|s| subset_fit(points, s.to_vec()))
        // The first step always moves from the 3-point start to an h-subset.
        .filter_map(|start| c_step(points, &start, h))
        .filter_map(|fit| concentrate(points, fit, h, 1))
        .collect();
    candidates.sort_by(|a, b| a.det.total_cmp(&b.det).then(a.subset.cmp(&b.subset)));
    candidates.dedup_by(|a, b| a.subset == b.subset);
    candidates
        .into_iter()
        .take(N_REFINE)
        .filter_map(|c| concentrate(points, c, h, MAX_CSTEPS))
        .min_by(|a, b| a.det.total_cmp(&b.det).then(a.subset.cmp(&b.subset)))
}

/// `P(χ²₄ ≤ x)` and `P(χ²₆ ≤ x)` in closed form.
fn chi2_cdf_4_6(x: f64) -> (f64, f64) {
    let e = (-x / 2.0).exp();
    let c4 = 1.0 - e * (1.0 + x / 2.0);
    let c6 = 1.0 - e * (1.0 + x / 2.0 + x * x / 8.0);
    (c4, c6)
}

/// Hardin & Rocke (2005) consistency factor `c` and Wishart degrees of freedom `ν_m`
/// for the raw MCD with `h = ⌊(n + p + 1)/2⌋`, `p = 2` (Croux–Haesbroeck asymptotics
/// with the Hardin–Rocke small-sample correction, as in `fdaoutlier`, but with the exact
/// consistency factor instead of a Monte-Carlo estimate).
fn hardin_rocke_factors(n: usize) -> (f64, f64) {
    let nf = n as f64;
    let h = ((n + 3) / 2) as f64;
    let alpha = (nf - h) / nf;
    // χ²₂ quantile at 1 − α: −2 ln α.
    let q = -2.0 * alpha.ln();
    let (cdf_p2, cdf_p4) = chi2_cdf_4_6(q);
    let ca = (1.0 - alpha) / cdf_p2;
    let c2 = -cdf_p2 / 2.0;
    let c3 = -cdf_p4 / 2.0;
    let c4 = 3.0 * c3;
    let b1 = ca * (c3 - c4) / (1.0 - alpha);
    let b2 = 0.5 + ca / (1.0 - alpha) * (c3 - q * (c2 + (1.0 - alpha) / 2.0) / P);
    let v1 = (1.0 - alpha) * b1 * b1 * (alpha * (ca * q / P - 1.0).powi(2) - 1.0)
        - 2.0 * c3 * ca * ca * (3.0 * (b1 - P * b2).powi(2) + (P + 2.0) * b2 * (2.0 * b1 - P * b2));
    let v2 = nf * (b1 * (b1 - P * b2) * (1.0 - alpha)).powi(2) * ca * ca;
    let m_asy = 2.0 / (ca * ca * (v1 / v2));
    let m = m_asy * (0.725 - 0.00663 * P - 0.078 * nf.ln()).exp();
    (ca, if m < P { m_asy } else { m })
}

/// Cutoff on the squared-distance scale: `F_{2, ν}(q) / (c ν / (2 ν_m))`, `ν = ν_m − 1`.
fn f_cutoff(quantile: f64, c: f64, m: f64) -> f64 {
    let nu = m - P + 1.0;
    // F(2, ν) quantile in closed form: P(F > f) = (1 + 2f/ν)^(−ν/2).
    let fq = nu / 2.0 * ((1.0 - quantile).powf(-2.0 / nu) - 1.0);
    let factor = c * nu / (P * m);
    fq / factor
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// Park–Miller LCG, exact in double arithmetic (identical stream in R).
    struct Lcg(f64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = (16807.0 * self.0) % 2_147_483_647.0;
            self.0 / 2_147_483_647.0
        }
    }

    /// The dataset of the R reference script (see `reference_values_match_fdaoutlier`).
    fn reference_data() -> FdMatrix {
        let (n, m) = (40, 50);
        let t: Vec<f64> = (0..m).map(|j| j as f64 / (m - 1) as f64).collect();
        let mut rng = Lcg(12345.0);
        let mut x = FdMatrix::zeros(n, m);
        for i in 0..n {
            let (u1, u2) = (rng.next(), rng.next());
            let a = 0.3 * (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos();
            for j in 0..m {
                x[(i, j)] = (2.0 * PI * t[j]).sin() + a + 0.2 * (rng.next() - 0.5);
            }
        }
        for j in 0..m {
            let s = (2.0 * PI * t[j]).sin();
            x[(0, j)] = s + 2.0;
            x[(1, j)] = -s;
            x[(2, j)] = s + 0.6 * (12.0 * PI * t[j]).sin();
        }
        x
    }

    fn rel_close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol * b.abs().max(1e-300)
    }

    /// Reference values: R 4.x, fdaoutlier 0.2.1 `dir_out(X)` (MO; VO·(m−1)/m),
    /// robustbase `covMcd(cbind(MO, VO), nsamp = "best")$best` (MCD subset), and the
    /// Hardin–Rocke / F formulas coded in R with `pchisq`/`qf`. The data come from the
    /// same LCG stream in R (script in quick task 261221-wo6 SUMMARY).
    #[test]
    fn reference_values_match_fdaoutlier() {
        let x = reference_data();
        assert!(rel_close(x[(3, 0)], -0.154_999_360_093_915_82, 1e-12));
        assert!(rel_close(x[(39, 49)], 0.009_310_703_733_690_67, 1e-10));

        let r = ms_outlyingness(&x, MsOutlyingnessConfig::default()).unwrap();
        let mo_ref = [
            (0, 7.475_800_329_167_741e+00),
            (1, -1.016_538_064_874_271e-01),
            (2, -9.251_744_394_352_421e-02),
            (3, -3.386_300_026_809_275e-01),
            (39, -5.362_154_333_605_37e-2),
        ];
        let vo_ref = [
            (0, 6.792_884_134_102_418e-01),
            (1, 2.737_442_773_533_754e+01),
            (2, 2.471_587_402_093_037e+00),
            (3, 4.708_451_437_291_861e-02),
            (39, 5.527_889_781_712_737e-02),
        ];
        for &(i, v) in &mo_ref {
            assert!(rel_close(r.mean_outlyingness[i], v, 1e-9), "MO[{i}]");
        }
        for &(i, v) in &vo_ref {
            assert!(rel_close(r.var_outlyingness[i], v, 1e-9), "VO[{i}]");
        }

        // robustbase covMcd best subset (1-based in R).
        let best_r = [
            4, 5, 6, 7, 9, 11, 13, 14, 15, 17, 18, 19, 20, 22, 27, 29, 31, 34, 37, 38, 40,
        ];
        let best: Vec<usize> = best_r.iter().map(|&k| k - 1).collect();
        assert_eq!(r.mcd_subset, best);
        assert!(rel_close(r.mcd_center[0], -1.114_238_916_085_523e-01, 1e-9));
        assert!(rel_close(r.mcd_center[1], 4.898_161_539_001_793e-02, 1e-9));
        assert!(rel_close(r.mcd_cov[0][0], 2.694_764_464_715_363e-01, 1e-9));
        assert!(rel_close(r.mcd_cov[0][1], -1.101_494_163_250_634e-04, 1e-8));
        assert!(rel_close(r.mcd_cov[1][1], 1.881_136_838_355_873e-05, 1e-9));
        let d_ref = [
            2.159_262_929_915_332e+04,
            3.978_826_172_224_391e+07,
            3.127_437_145_523_965e+05,
            4.025_818_497_867_829e-01,
        ];
        for (i, &d) in d_ref.iter().enumerate() {
            assert!(rel_close(r.distance[i], d, 1e-8), "distance[{i}]");
        }

        assert!(rel_close(
            r.consistency_factor,
            3.063_175_377_076_687,
            1e-12
        ));
        assert!(rel_close(r.wishart_df, 4.456_548_039_797_358, 1e-12));
        assert!(rel_close(r.cutoff, 2.423_007_323_555_611e+01, 1e-10));
        // Raw-MCD + F rule computed in R flags these rows (1-based):
        // 1 2 3 10 16 24 25 26 32 36 39.
        let flags_r = [1, 2, 3, 10, 16, 24, 25, 26, 32, 36, 39];
        let flags: Vec<usize> = flags_r.iter().map(|&k| k - 1).collect();
        assert_eq!(r.outliers, flags);
    }

    /// The issue's three outlier types: shift ranks top in |MO|, flipped and
    /// oscillation rank top in VO (the oscillation is missed by
    /// `magnitude_shape_outlyingness`).
    #[test]
    fn ranks_shift_flip_oscillation() {
        let x = reference_data();
        let r = ms_outlyingness(&x, MsOutlyingnessConfig::default()).unwrap();
        let rank = |v: &[f64], i: usize| v.iter().filter(|&&w| w > v[i]).count() + 1;
        let abs_mo: Vec<f64> = r.mean_outlyingness.iter().map(|v| v.abs()).collect();
        assert_eq!(rank(&abs_mo, 0), 1, "shift: |MO| rank");
        assert_eq!(rank(&r.var_outlyingness, 1), 1, "flipped: VO rank");
        assert_eq!(rank(&r.var_outlyingness, 2), 2, "oscillation: VO rank");
        assert!(rank(&r.var_outlyingness, 0) <= 3);
        for i in 0..3 {
            assert!(r.outliers.contains(&i), "row {i} flagged");
        }
    }

    /// Hand-computed MO/VO on a 5 × 2 example.
    #[test]
    fn hand_computed_mo_vo() {
        // Columns: [0, 1, 2, 3, 10] and [0, 2, 4, 6, 8].
        // col 0: med 2, |dev| = 2,1,0,1,8 → MAD = 1.4826·1; O = (-2,-1,0,1,8)/1.4826.
        // col 1: med 4, |dev| = 4,2,0,2,4 → MAD = 1.4826·2; O = (-2,-1,0,1,2)/1.4826.
        let x = FdMatrix::from_column_major(
            vec![0.0, 1.0, 2.0, 3.0, 10.0, 0.0, 2.0, 4.0, 6.0, 8.0],
            5,
            2,
        )
        .unwrap();
        let (mo, vo) = directional_outlyingness(&x).unwrap();
        let k: f64 = 1.4826;
        let o: [(f64, f64); 5] = [
            (-2.0, -2.0),
            (-1.0, -1.0),
            (0.0, 0.0),
            (1.0, 1.0),
            (8.0, 2.0),
        ];
        for (i, &(a, b)) in o.iter().enumerate() {
            let (a, b) = (a / k, b / k);
            let m = (a + b) / 2.0;
            let v = ((a - m).powi(2) + (b - m).powi(2)) / 2.0;
            assert!((mo[i] - m).abs() < 1e-14, "MO[{i}]");
            assert!((vo[i] - v).abs() < 1e-14, "VO[{i}]");
        }
    }

    /// A zero-MAD time point is skipped: adding a constant column leaves MO/VO unchanged.
    #[test]
    fn zero_mad_column_is_skipped() {
        let x = reference_data();
        let (n, m) = x.shape();
        let mut y = FdMatrix::zeros(n, m + 1);
        for i in 0..n {
            for j in 0..m {
                y[(i, j + 1)] = x[(i, j)];
            }
        }
        let a = ms_outlyingness(&x, MsOutlyingnessConfig::default()).unwrap();
        let b = ms_outlyingness(&y, MsOutlyingnessConfig::default()).unwrap();
        assert_eq!(a.mean_outlyingness, b.mean_outlyingness);
        assert_eq!(a.var_outlyingness, b.var_outlyingness);
    }

    /// Affine invariance of the MCD distance: scaling the data leaves MO/VO unchanged
    /// (O is scale-free), and the exhaustive search for small n is deterministic.
    #[test]
    fn scale_invariant_and_small_n_exhaustive() {
        let x = reference_data();
        let small = x.select_rows(&(0..20).collect::<Vec<_>>());
        let mut scaled = small.clone();
        for v in scaled.as_mut_slice() {
            *v = 3.0 * *v - 1.0;
        }
        let mut cfg = MsOutlyingnessConfig::default();
        let a = ms_outlyingness(&small, cfg).unwrap();
        cfg.seed = 7; // unused: C(20, 3) = 1140 ≤ 5000 → all starts
        let b = ms_outlyingness(&scaled, cfg).unwrap();
        assert_eq!(a.mcd_subset, b.mcd_subset);
        for i in 0..20 {
            assert!((a.mean_outlyingness[i] - b.mean_outlyingness[i]).abs() < 1e-12);
            assert!(rel_close(b.distance[i], a.distance[i], 1e-8));
        }
    }

    /// The MCD subset found is no worse than any of 2000 random h-subsets refined by C-steps
    /// and is a fixed point of the concentration step.
    #[test]
    fn mcd_subset_is_c_step_fixed_point() {
        let x = reference_data();
        let r = ms_outlyingness(&x, MsOutlyingnessConfig::default()).unwrap();
        let pts: Vec<[f64; 2]> = (0..40)
            .map(|i| [r.mean_outlyingness[i], r.var_outlyingness[i]])
            .collect();
        let fit = subset_fit(&pts, r.mcd_subset.clone()).unwrap();
        let next = c_step(&pts, &fit, 21).unwrap();
        assert_eq!(next.subset, fit.subset);
        let mut rng = StdRng::seed_from_u64(1);
        for _ in 0..2000 {
            let s = rand::seq::index::sample(&mut rng, 40, 21).into_vec();
            if let Some(f) = subset_fit(&pts, s) {
                let f = concentrate(&pts, f, 21, MAX_CSTEPS).unwrap();
                assert!(f.det >= fit.det * (1.0 - 1e-12));
            }
        }
    }

    #[test]
    fn rejects_invalid_input() {
        let x = reference_data();
        let tiny = FdMatrix::zeros(3, 10);
        assert!(matches!(
            ms_outlyingness(&tiny, MsOutlyingnessConfig::default()),
            Err(FdarError::InvalidDimension { .. })
        ));
        let cfg = MsOutlyingnessConfig {
            quantile: 1.0,
            ..MsOutlyingnessConfig::default()
        };
        assert!(ms_outlyingness(&x, cfg).is_err());
        let cfg = MsOutlyingnessConfig {
            n_starts: 0,
            ..MsOutlyingnessConfig::default()
        };
        assert!(ms_outlyingness(&x, cfg).is_err());
        let mut bad = x.clone();
        bad[(2, 3)] = f64::NAN;
        assert!(ms_outlyingness(&bad, MsOutlyingnessConfig::default()).is_err());
        // All curves identical → MAD = 0 everywhere.
        let flat = FdMatrix::zeros(10, 5);
        assert!(matches!(
            ms_outlyingness(&flat, MsOutlyingnessConfig::default()),
            Err(FdarError::ComputationFailed { .. })
        ));
    }
}
