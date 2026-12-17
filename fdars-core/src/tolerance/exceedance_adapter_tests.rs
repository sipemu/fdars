//! Tests of the exceedance-region adapters for partial-curve conformal
//! predictions and two-sample SCBs (GH #105).

use super::*;
use crate::conformal::{
    partial_conformal_fit, partial_conformal_predict, PartialAmplitudeBand, PartialConformalConfig,
    PartialConformalPrediction,
};
use crate::error::FdarError;
use crate::inference::{scb_two_sample_band, ScbTwoSampleBand};
use crate::matrix::FdMatrix;
use crate::regions::SignificanceDirection;

fn grid(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1) as f64).collect()
}

fn row(y: &[f64]) -> FdMatrix {
    FdMatrix::from_slice(y, 1, y.len()).unwrap()
}

/// Tent of height 1 at grid index `c`, support `±w` grid steps.
fn tent(m: usize, c: usize, w: usize) -> Vec<f64> {
    (0..m)
        .map(|j| (1.0 - (j as f64 - c as f64).abs() / w as f64).max(0.0))
        .collect()
}

fn partial_prediction(band: PartialAmplitudeBand) -> (Vec<f64>, PartialConformalPrediction) {
    let m = 41;
    let t = grid(m);
    let n = 24;
    let mut data = FdMatrix::zeros(n, m);
    for i in 0..n {
        let a = 0.8 + 0.4 * (i as f64 / n as f64);
        let shift = 0.1 * ((i * 7 % 5) as f64 / 4.0 - 0.5);
        for j in 0..m {
            data[(i, j)] = a * (-(t[j] - 0.5 - shift).powi(2) / 0.02).exp();
        }
    }
    let cfg = PartialConformalConfig {
        alpha: 0.25,
        band,
        ..PartialConformalConfig::default()
    };
    let model = partial_conformal_fit(&data, &t, &cfg).unwrap();
    let observed: Vec<f64> = data.row(0)[..20].to_vec();
    let pred = partial_conformal_predict(&model, &observed, &cfg).unwrap();
    (t, pred)
}

// ─── PartialConformalPrediction ─────────────────────────────────────────────

/// Injected spike and dip on the simultaneous amplitude band (constant
/// half-width `h`): with a tent of height `3h` above the band midpoint and
/// support `±w`, the excess `−h + 3h·tent` is linear between grid points, so
/// the region is `[c − 2w/3, c + 2w/3]`, the maximal deviation `2h` (2
/// half-widths) and the area `½ · (4w/3) · 2h`.
#[test]
fn partial_simultaneous_injected_excursions_hand_computed() {
    let (t, pred) = partial_prediction(PartialAmplitudeBand::Simultaneous);
    let m = t.len();
    let (lo, up) = (&pred.amplitude_lower, &pred.amplitude_upper);
    let hw: Vec<f64> = lo.iter().zip(up).map(|(l, u)| (u - l) / 2.0).collect();
    let h = hw[0];
    assert!(h > 0.0 && h.is_finite());
    assert!(
        hw.iter().all(|&v| (v - h).abs() <= 1e-12 * h),
        "constant scale"
    );
    let mid: Vec<f64> = lo.iter().zip(up).map(|(l, u)| (l + u) / 2.0).collect();
    let (spike, dip) = (tent(m, 30, 4), tent(m, 10, 4));
    let y: Vec<f64> = (0..m)
        .map(|j| mid[j] + 3.0 * h * (spike[j] - dip[j]))
        .collect();
    let cfg = ExceedanceConfig::default();
    let res = pred.exceedance_regions(&row(&y), &t, &cfg).unwrap();
    // The adapter is the free function on the amplitude band.
    assert_eq!(
        res,
        band_exceedance_regions(&row(&y), &t, lo, up, &cfg).unwrap()
    );
    let c = &res.curves[0];
    assert!(c.flagged && c.any_exceedance);
    assert_eq!(c.regions.len(), 2);
    let w = 4.0 * (t[1] - t[0]);
    let tol = 1e-9;
    for (r, side, centre) in [
        (&c.regions[0], ExceedanceSide::Below, t[10]),
        (&c.regions[1], ExceedanceSide::Above, t[30]),
    ] {
        assert_eq!(r.side, side);
        assert!((r.start - (centre - 2.0 * w / 3.0)).abs() < tol, "{r:?}");
        assert!((r.end - (centre + 2.0 * w / 3.0)).abs() < tol, "{r:?}");
        assert!((r.max_deviation - 2.0 * h).abs() < tol * h.max(1.0));
        assert!((r.max_deviation_bandwidths - 2.0).abs() < tol);
        assert_eq!(r.max_deviation_t, centre);
        assert!((r.area - 0.5 * (4.0 * w / 3.0) * 2.0 * h).abs() < tol);
    }
    // The band midpoint itself is inside.
    let clean = pred.exceedance_regions(&row(&mid), &t, &cfg).unwrap();
    assert!(!clean.curves[0].flagged && clean.curves[0].regions.is_empty());
}

/// Pointwise band: the adapter equals the free function, and an aligned curve
/// put strictly above the upper limit on a block of grid points is flagged
/// there (side Above) and nowhere else.
#[test]
fn partial_pointwise_band_block_excursion() {
    let (t, pred) = partial_prediction(PartialAmplitudeBand::Pointwise);
    let m = t.len();
    let (lo, up) = (&pred.amplitude_lower, &pred.amplitude_upper);
    let mut y: Vec<f64> = lo.iter().zip(up).map(|(l, u)| (l + u) / 2.0).collect();
    for j in 24..=28 {
        y[j] = up[j] + 0.5;
    }
    let cfg = ExceedanceConfig::default();
    let res = pred.exceedance_regions(&row(&y), &t, &cfg).unwrap();
    assert_eq!(
        res,
        band_exceedance_regions(&row(&y), &t, lo, up, &cfg).unwrap()
    );
    let c = &res.curves[0];
    assert_eq!(c.regions.len(), 1);
    let r = &c.regions[0];
    assert_eq!(
        (r.side, r.start_idx, r.end_idx),
        (ExceedanceSide::Above, 24, 28)
    );
    assert!(r.start > t[23] && r.start < t[24] && r.end > t[28] && r.end < t[29]);
    assert!((r.max_deviation - 0.5).abs() < 1e-12);
    assert_eq!(m, y.len());
}

#[test]
fn partial_adapter_errors() {
    let (t, pred) = partial_prediction(PartialAmplitudeBand::Simultaneous);
    let y = pred.amplitude_center.clone();
    let cfg = ExceedanceConfig::default();
    // Wrong grid length.
    assert!(matches!(
        pred.exceedance_regions(&row(&y), &t[..40], &cfg),
        Err(FdarError::InvalidDimension { .. })
    ));
    // Non-finite aligned curve.
    let mut bad = y.clone();
    bad[3] = f64::NAN;
    assert!(pred.exceedance_regions(&row(&bad), &t, &cfg).is_err());
    // Unbounded conformal set at a grid point.
    let mut p = pred.clone();
    p.amplitude_upper[7] = f64::INFINITY;
    match p.exceedance_regions(&row(&y), &t, &cfg) {
        Err(FdarError::InvalidParameter { parameter, message }) => {
            assert_eq!(parameter, "amplitude band");
            assert!(message.contains("grid point 7"), "{message}");
        }
        other => panic!("unexpected {other:?}"),
    }
}

// ─── ScbTwoSampleBand ───────────────────────────────────────────────────────

/// Two samples whose mean difference has an injected dip around t = 0.25 and
/// bump around t = 0.7.
fn two_samples(m: usize, n: usize) -> (Vec<f64>, FdMatrix, FdMatrix) {
    let t = grid(m);
    let (mut a, mut b) = (FdMatrix::zeros(n, m), FdMatrix::zeros(n, m));
    for i in 0..n {
        for j in 0..m {
            let noise = 0.1 * (((i * 31 + j * 17) % 13) as f64 / 6.0 - 1.0);
            let noise_b = 0.1 * (((i * 7 + j * 29 + 3) % 11) as f64 / 5.0 - 1.0);
            let bump = (-((t[j] - 0.7) / 0.06).powi(2)).exp();
            let dip = -0.8 * (-((t[j] - 0.25) / 0.05).powi(2)).exp();
            a[(i, j)] = (3.0 * t[j]).sin() + bump + dip + noise;
            b[(i, j)] = (3.0 * t[j]).sin() + noise_b;
        }
    }
    (t, a, b)
}

#[test]
fn scb_zero_null_reproduces_regions_and_decision() {
    let (t, a, b) = two_samples(60, 40);
    let band = scb_two_sample_band(
        &a,
        &b,
        &t,
        0.03,
        400,
        0.95,
        MultiplierDistribution::Gaussian,
    )
    .unwrap();
    let res = band
        .exceedance_regions(&t, None, &ExceedanceConfig::default())
        .unwrap();
    assert_eq!(res.curves.len(), 1);
    let c = &res.curves[0];
    assert!(band.rejected);
    assert_eq!(c.flagged, band.rejected);
    // Grid extent and side identical to the existing `regions`.
    let ours: Vec<(usize, usize, ExceedanceSide)> = c
        .regions
        .iter()
        .map(|r| (r.start_idx, r.end_idx, r.side))
        .collect();
    let theirs: Vec<(usize, usize, ExceedanceSide)> = band
        .regions
        .iter()
        .map(|r| {
            let side = match r.direction {
                SignificanceDirection::Positive => ExceedanceSide::Above,
                SignificanceDirection::Negative => ExceedanceSide::Below,
            };
            (r.start_idx, r.end_idx, side)
        })
        .collect();
    assert_eq!(ours, theirs);
    // The injected excursions are found, on the right side, inside their support.
    let below: Vec<_> = c
        .regions
        .iter()
        .filter(|r| r.side == ExceedanceSide::Below)
        .collect();
    let above: Vec<_> = c
        .regions
        .iter()
        .filter(|r| r.side == ExceedanceSide::Above)
        .collect();
    assert_eq!((below.len(), above.len()), (1, 1), "{:?}", c.regions);
    assert!(below[0].start > 0.1 && below[0].end < 0.4 && below[0].start < 0.25);
    assert!(below[0].end > 0.25);
    assert!(above[0].start > 0.5 && above[0].end < 0.9 && above[0].start < 0.7);
    assert!(above[0].end > 0.7);
    // Standardised excursion: max over regions of bandwidths + 1 = statistic.
    let max_bw = c
        .regions
        .iter()
        .map(|r| r.max_deviation_bandwidths)
        .fold(0.0_f64, f64::max);
    assert!((max_bw + 1.0 - band.statistic).abs() < 1e-9 * band.statistic);
}

#[test]
fn scb_no_difference_is_consistent_with_decision() {
    let (t, a, _) = two_samples(50, 30);
    let mut b = a.clone();
    for i in 0..30 {
        for j in 0..50 {
            b[(i, j)] += 0.05 * (((i * 13 + j * 5) % 7) as f64 / 3.0 - 1.0);
        }
    }
    let band = scb_two_sample_band(
        &a,
        &b,
        &t,
        0.03,
        300,
        0.95,
        MultiplierDistribution::Gaussian,
    )
    .unwrap();
    let res = band
        .exceedance_regions(&t, None, &ExceedanceConfig::default())
        .unwrap();
    assert_eq!(res.curves[0].flagged, band.rejected);
    assert_eq!(res.curves[0].regions.len(), band.regions.len());
}

/// Hand-computed band with a non-zero null difference.
#[test]
fn scb_hand_computed_null_difference() {
    let t = [0.0, 1.0, 2.0, 3.0, 4.0];
    let estimate = vec![0.0, 1.0, 3.0, 1.0, 0.0];
    let half_width = vec![1.0; 5];
    let band = ScbTwoSampleBand {
        lower: estimate.iter().map(|e| e - 1.0).collect(),
        upper: estimate.iter().map(|e| e + 1.0).collect(),
        estimate: estimate.clone(),
        half_width,
        critical_value: 2.0,
        confidence: 0.95,
        statistic: 3.0,
        rejected: true,
        regions: Vec::new(),
    };
    let cfg = ExceedanceConfig::default();
    // δ₀ = 0.5: acceptance band [-0.5, 1.5]; excess above = [-1.5, -0.5, 1.5, -0.5, -1.5]
    // → start 1 + 0.5/2 = 1.25, end 2.75, area ½·1.5·1.5, max 1.5 (1.5 half-widths).
    let null = [0.5; 5];
    let res = band.exceedance_regions(&t, Some(&null), &cfg).unwrap();
    let c = &res.curves[0];
    assert!(c.flagged);
    assert_eq!(c.regions.len(), 1);
    let r = &c.regions[0];
    assert_eq!(r.side, ExceedanceSide::Above);
    assert!((r.start - 1.25).abs() < 1e-12 && (r.end - 2.75).abs() < 1e-12);
    assert!((r.area - 1.125).abs() < 1e-12);
    assert!((r.max_deviation - 1.5).abs() < 1e-12);
    assert!((r.max_deviation_bandwidths - 1.5).abs() < 1e-12);
    // δ₀ = 4 everywhere: the estimate is significantly below at t = 0, 1, 3, 4
    // (est < 3) and inside at t = 2 (|3 − 4| = 1, touching = inside).
    let res = band.exceedance_regions(&t, Some(&[4.0; 5]), &cfg).unwrap();
    let sides: Vec<_> = res.curves[0]
        .regions
        .iter()
        .map(|r| (r.side, r.start_idx, r.end_idx))
        .collect();
    assert_eq!(
        sides,
        vec![(ExceedanceSide::Below, 0, 1), (ExceedanceSide::Below, 3, 4)]
    );
    // δ₀ = estimate: nothing is significant.
    let res = band.exceedance_regions(&t, Some(&estimate), &cfg).unwrap();
    assert!(!res.curves[0].flagged);
    // Errors.
    assert!(matches!(
        band.exceedance_regions(&t, Some(&[0.0; 4]), &cfg),
        Err(FdarError::InvalidDimension {
            parameter: "null_difference",
            ..
        })
    ));
    assert!(matches!(
        band.exceedance_regions(&t, Some(&[0.0, f64::NAN, 0.0, 0.0, 0.0]), &cfg),
        Err(FdarError::InvalidParameter {
            parameter: "null_difference",
            ..
        })
    ));
    assert!(band.exceedance_regions(&t[..4], None, &cfg).is_err());
}

/// For a non-zero constant null, the flagged grid points are exactly those
/// where the confidence band excludes it.
#[test]
fn scb_constant_null_matches_band_exclusion() {
    let (t, a, b) = two_samples(60, 40);
    let band = scb_two_sample_band(
        &a,
        &b,
        &t,
        0.03,
        400,
        0.95,
        MultiplierDistribution::Gaussian,
    )
    .unwrap();
    for c0 in [-0.4, 0.3, 0.6] {
        let res = band
            .exceedance_regions(&t, Some(&vec![c0; t.len()]), &ExceedanceConfig::default())
            .unwrap();
        let mut ours = vec![None; t.len()];
        for r in &res.curves[0].regions {
            for slot in &mut ours[r.start_idx..=r.end_idx] {
                *slot = Some(r.side);
            }
        }
        for j in 0..t.len() {
            let expect = if band.lower[j] > c0 {
                Some(ExceedanceSide::Above)
            } else if band.upper[j] < c0 {
                Some(ExceedanceSide::Below)
            } else {
                None
            };
            assert_eq!(ours[j], expect, "c0 = {c0}, j = {j}");
        }
    }
}
