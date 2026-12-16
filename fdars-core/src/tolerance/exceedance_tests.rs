//! Tests for per-curve band exceedance regions (GH #100).

use super::*;
use crate::error::FdarError;
use crate::matrix::FdMatrix;
use rand::prelude::*;
use rand_distr::StandardNormal;

const TOL: f64 = 1e-12;

fn from_rows(rows: &[Vec<f64>]) -> FdMatrix {
    let n = rows.len();
    let m = rows[0].len();
    let mut d = FdMatrix::zeros(n, m);
    for (i, r) in rows.iter().enumerate() {
        for (j, &v) in r.iter().enumerate() {
            d[(i, j)] = v;
        }
    }
    d
}

fn run(rows: &[Vec<f64>], t: &[f64], lo: &[f64], up: &[f64], min_d: f64) -> BandExceedanceResult {
    let cfg = ExceedanceConfig {
        min_duration: min_d,
    };
    band_exceedance_regions(&from_rows(rows), t, lo, up, &cfg).unwrap()
}

// ─── Hand-computed interpolation cases ──────────────────────────────────────

#[test]
fn hand_computed_nonuniform_grid_varying_band() {
    // t = [0, 1, 3, 4], band ±[1, 1, 2, 2], y = [0, 3, 4, 0].
    // Excess above = [-1, 2, 2, -2].
    // start: 0 + 1·(-1)/(-1-2) = 1/3;  end: 3 + 1·2/(2+2) = 3.5.
    // area: 0.5·2·(1-1/3) + (2+2)/2·2 + 0.5·2·0.5 = 2/3 + 4 + 1/2 = 31/6.
    // max deviation 2 (first attained at t = 1), in half-widths max(2/1, 2/2) = 2.
    let t = [0.0, 1.0, 3.0, 4.0];
    let lo = [-1.0, -1.0, -2.0, -2.0];
    let up = [1.0, 1.0, 2.0, 2.0];
    let res = run(&[vec![0.0, 3.0, 4.0, 0.0]], &t, &lo, &up, 0.0);
    let c = &res.curves[0];
    assert!(c.flagged && c.any_exceedance);
    assert_eq!(c.regions.len(), 1);
    let r = &c.regions[0];
    assert_eq!(r.side, ExceedanceSide::Above);
    assert!((r.start - 1.0 / 3.0).abs() < TOL);
    assert!((r.end - 3.5).abs() < TOL);
    assert!((r.duration - 19.0 / 6.0).abs() < TOL);
    assert_eq!((r.start_idx, r.end_idx), (1, 2));
    assert!((r.area - 31.0 / 6.0).abs() < TOL);
    assert!((r.max_deviation - 2.0).abs() < TOL);
    assert_eq!(r.max_deviation_t, 1.0);
    assert!((r.max_deviation_bandwidths - 2.0).abs() < TOL);
    assert!((c.total_time_outside - 19.0 / 6.0).abs() < TOL);
    assert!((c.total_area - 31.0 / 6.0).abs() < TOL);

    // Independent check: at the crossing points the linear interpolants of the
    // curve and of the upper limit coincide.
    let interp = |v: &[f64], x: f64| {
        let j = t.iter().rposition(|&tj| tj <= x).unwrap().min(t.len() - 2);
        v[j] + (v[j + 1] - v[j]) * (x - t[j]) / (t[j + 1] - t[j])
    };
    let y = [0.0, 3.0, 4.0, 0.0];
    for x in [r.start, r.end] {
        assert!((interp(&y, x) - interp(&up, x)).abs() < TOL);
    }
}

#[test]
fn regions_touching_domain_boundaries() {
    // y = [5, 0, 5], band ±1: outside at both ends.
    // Excess above = [4, -1, 4] → [0, 0.8] and [1.2, 2]; areas 0.5·4·0.8 = 1.6.
    let t = [0.0, 1.0, 2.0];
    let res = run(&[vec![5.0, 0.0, 5.0]], &t, &[-1.0; 3], &[1.0; 3], 0.0);
    let rs = &res.curves[0].regions;
    assert_eq!(rs.len(), 2);
    assert!((rs[0].start - 0.0).abs() < TOL && (rs[0].end - 0.8).abs() < TOL);
    assert!((rs[1].start - 1.2).abs() < TOL && (rs[1].end - 2.0).abs() < TOL);
    for r in rs {
        assert!((r.area - 1.6).abs() < TOL);
        assert!((r.max_deviation - 4.0).abs() < TOL);
    }
    assert!((res.curves[0].total_time_outside - 1.6).abs() < TOL);
}

#[test]
fn crossing_through_the_band_gives_two_adjacent_regions() {
    // y goes from 2 to -2 on [0, 1], band ±1: above until 0.25, below from 0.75.
    let t = [0.0, 1.0];
    let res = run(&[vec![2.0, -2.0]], &t, &[-1.0; 2], &[1.0; 2], 0.0);
    let rs = &res.curves[0].regions;
    assert_eq!(rs.len(), 2);
    assert_eq!(rs[0].side, ExceedanceSide::Above);
    assert!((rs[0].start - 0.0).abs() < TOL && (rs[0].end - 0.25).abs() < TOL);
    assert!((rs[0].area - 0.125).abs() < TOL);
    assert_eq!(rs[1].side, ExceedanceSide::Below);
    assert!((rs[1].start - 0.75).abs() < TOL && (rs[1].end - 1.0).abs() < TOL);
    assert!((rs[1].area - 0.125).abs() < TOL);
}

#[test]
fn touching_the_band_is_inside_and_zero_width_band() {
    let t = [0.0, 1.0, 2.0];
    let res = run(&[vec![0.0, 1.0, -1.0]], &t, &[-1.0; 3], &[1.0; 3], 0.0);
    assert!(!res.curves[0].flagged && !res.curves[0].any_exceedance);
    assert_eq!(res.curves[0].total_time_outside, 0.0);
    assert_eq!(res.n_flagged, 0);

    // Zero-width band: deviation in half-widths is +∞.
    let res = run(&[vec![0.0, 0.5, 0.0]], &t, &[0.0; 3], &[0.0; 3], 0.0);
    // Excess above = [0, 0.5, 0]: only t = 1 is strictly outside; the linear
    // excess is positive on (0, 2), so the crossings are the grid ends.
    let r_all = &res.curves[0].regions;
    assert_eq!(r_all.len(), 1);
    let r = &r_all[0];
    assert_eq!((r.start_idx, r.end_idx), (1, 1));
    assert!((r.start - 0.0).abs() < TOL && (r.end - 2.0).abs() < TOL);
    assert!((r.area - 0.5).abs() < TOL);
    assert!(r.max_deviation_bandwidths.is_infinite());
}

#[test]
fn single_grid_point() {
    let res = run(&[vec![3.0]], &[0.5], &[-1.0], &[1.0], 0.0);
    let r = &res.curves[0].regions[0];
    assert_eq!((r.start, r.end, r.duration, r.area), (0.5, 0.5, 0.0, 0.0));
    assert!((r.max_deviation - 2.0).abs() < TOL);
}

// ─── Minimal-duration filter ────────────────────────────────────────────────

#[test]
fn min_duration_filter() {
    // Spike above on [0.5, 1.5] (duration 1) and dip below on [3.5, 6.5]
    // (duration 3), band ±1, integer grid 0..=8.
    let t: Vec<f64> = (0..9).map(|j| j as f64).collect();
    let y = vec![0.0, 3.0, 0.0, 0.0, -3.0, -3.0, -3.0, 0.0, 0.0];
    // crossings: 0 → 3 crosses 1 at 1/3; so spike = [1/3, 5/3] (duration 4/3);
    // 0 → -3 crosses -1 at 3 + 1/3; -3 → 0 at 7 - 1/3 → dip = [10/3, 20/3] (10/3).
    let lo = vec![-1.0; 9];
    let up = vec![1.0; 9];
    let rows = [y];
    let all = run(&rows, &t, &lo, &up, 0.0);
    let c = &all.curves[0];
    assert_eq!(c.regions.len(), 2);
    assert!((c.regions[0].duration - 4.0 / 3.0).abs() < TOL);
    assert!((c.regions[1].duration - 10.0 / 3.0).abs() < TOL);
    assert!((c.total_time_outside - 14.0 / 3.0).abs() < TOL);

    let filt = run(&rows, &t, &lo, &up, 2.0);
    let c = &filt.curves[0];
    assert!(c.flagged && c.any_exceedance);
    assert_eq!(c.regions.len(), 1);
    assert_eq!(c.regions[0].side, ExceedanceSide::Below);
    assert!((c.total_time_outside - 10.0 / 3.0).abs() < TOL);

    // Boundary: a region whose duration equals min_duration is kept.
    let eq = run(&rows, &t, &lo, &up, 10.0 / 3.0);
    assert_eq!(eq.curves[0].regions.len(), 1);

    // Everything filtered: still flagged (calibrated decision), no regions.
    let none = run(&rows, &t, &lo, &up, 4.0);
    let c = &none.curves[0];
    assert!(c.flagged && !c.any_exceedance);
    assert_eq!(c.total_time_outside, 0.0);
    assert_eq!(c.max_deviation, 0.0);
    assert_eq!((none.n_flagged, none.n_with_regions), (1, 0));
}

// ─── Injected events on simulated curves ────────────────────────────────────

/// Smooth random curves on [0, 60] ("minutes"): mean profile + 3 random
/// Fourier components.
fn sim_curves(n: usize, t: &[f64], rng: &mut StdRng) -> FdMatrix {
    let m = t.len();
    let mut d = FdMatrix::zeros(n, m);
    for i in 0..n {
        let z: Vec<f64> = (0..3)
            .map(|_| rng.sample::<f64, _>(StandardNormal))
            .collect();
        for j in 0..m {
            let s = t[j] / 60.0;
            let mean = 150.0 * (1.0 - (-6.0 * s).exp());
            let dev = 3.0 * z[0] * (std::f64::consts::PI * s).sin()
                + 2.0 * z[1] * (2.0 * std::f64::consts::PI * s).sin()
                + 1.0 * z[2] * (3.0 * std::f64::consts::PI * s).cos();
            d[(i, j)] = mean + dev;
        }
    }
    d
}

#[test]
fn injected_dips_and_spikes_are_recovered() {
    let m = 241;
    let t: Vec<f64> = (0..m).map(|j| 60.0 * j as f64 / (m - 1) as f64).collect();
    let dt = t[1] - t[0];
    let mut rng = StdRng::seed_from_u64(100);
    let train = sim_curves(200, &t, &mut rng);
    let band =
        conformal_prediction_band(&train, 0.5, 0.95, NonConformityScore::SupNorm, 7).expect("band");
    let hw = band.half_width[0];
    let depth = 20.0 * hw;

    let mut checked = 0;
    while checked < 30 {
        let base = sim_curves(1, &t, &mut rng).row(0);
        // Use clean bases that lie inside the band, so that the injected event
        // is the only exceedance (localisation test, not a calibration test).
        let inside = (0..m).all(|j| base[j] >= band.lower[j] && base[j] <= band.upper[j]);
        if !inside {
            continue;
        }
        // Event: a dip on [a, a + len] and a spike on [b, b + len2] (minutes).
        let a = rng.gen_range(2.0..25.0);
        let len = rng.gen_range(0.5..6.0);
        let b = rng.gen_range(32.0..50.0);
        let len2 = rng.gen_range(0.3..3.0);
        let mut y = base.clone();
        for j in 0..m {
            if t[j] >= a && t[j] <= a + len {
                y[j] -= depth;
            }
            if t[j] >= b && t[j] <= b + len2 {
                y[j] += depth;
            }
        }
        let data = from_rows(&[y]);
        let res = band
            .exceedance_regions(&data, &t, &ExceedanceConfig::default())
            .unwrap();
        let c = &res.curves[0];
        assert!(c.flagged);
        assert_eq!(c.regions.len(), 2, "a={a} len={len} b={b} len2={len2}");
        let (dip, spike) = (&c.regions[0], &c.regions[1]);
        assert_eq!(dip.side, ExceedanceSide::Below);
        assert_eq!(spike.side, ExceedanceSide::Above);
        for (r, s, e) in [(dip, a, a + len), (spike, b, b + len2)] {
            assert!((r.start - s).abs() <= dt, "start {} vs {}", r.start, s);
            assert!((r.end - e).abs() <= dt, "end {} vs {}", r.end, e);
            // Base inside the band ⇒ distance beyond the limit in [depth − 2hw, depth].
            assert!(r.max_deviation <= depth + 1e-9 && r.max_deviation >= depth - 2.0 * hw);
            assert!(r.max_deviation_t >= s && r.max_deviation_t <= e);
            let bw = r.max_deviation_bandwidths;
            assert!(bw <= depth / hw + 1e-9 && bw >= depth / hw - 2.0);
            // Area between (depth − 2hw)·(core duration) and depth·duration.
            assert!(r.area <= depth * r.duration + 1e-9);
            assert!(r.area >= (depth - 2.0 * hw) * (r.duration - 2.0 * dt));
        }
        assert!((c.total_time_outside - dip.duration - spike.duration).abs() < 1e-9);
        checked += 1;
    }
}

// ─── False-alarm rate of a calibrated band ──────────────────────────────────

#[test]
fn conformal_supnorm_band_false_alarm_rate_on_clean_curves() {
    // Split conformal with the sup-norm score: for an exchangeable new curve,
    // P(score > q) = 1 − k/(n_cal + 1) with q the k-th order statistic of the
    // n_cal calibration scores (exact without ties). `flagged` must be exactly
    // that decision, so its MC rate must match within 4σ.
    let m = 30;
    let t: Vec<f64> = (0..m).map(|j| 60.0 * j as f64 / (m - 1) as f64).collect();
    let (n, cal_fraction, coverage) = (40usize, 0.5, 0.9);
    let n_cal = ((n as f64) * cal_fraction).max(1.0).min((n - 2) as f64) as usize;
    let level = (((n_cal + 1) as f64 * coverage).ceil() / n_cal as f64).min(1.0);
    let k = ((n_cal as f64 * level).ceil() as usize).min(n_cal);
    let expected = 1.0 - k as f64 / (n_cal + 1) as f64;
    assert!(expected <= 1.0 - coverage + 1e-12);

    let reps = 4000;
    let mut rng = StdRng::seed_from_u64(2024);
    let mut flags = 0usize;
    for r in 0..reps {
        let train = sim_curves(n, &t, &mut rng);
        let band = conformal_prediction_band(
            &train,
            cal_fraction,
            coverage,
            NonConformityScore::SupNorm,
            r as u64,
        )
        .unwrap();
        let new = sim_curves(1, &t, &mut rng);
        let res = band
            .exceedance_regions(&new, &t, &ExceedanceConfig::default())
            .unwrap();
        let sup = (0..m)
            .map(|j| (new[(0, j)] - band.center[j]).abs())
            .fold(0.0_f64, f64::max);
        assert_eq!(res.curves[0].flagged, sup > band.half_width[0]);
        flags += usize::from(res.curves[0].flagged);
    }
    let rate = flags as f64 / reps as f64;
    let sd = (expected * (1.0 - expected) / reps as f64).sqrt();
    assert!(
        (rate - expected).abs() <= 4.0 * sd,
        "rate {rate} vs expected {expected} (4σ = {})",
        4.0 * sd
    );
    assert!(rate <= (1.0 - coverage) + 4.0 * sd);
}

// ─── Adapters ───────────────────────────────────────────────────────────────

#[test]
fn tolerance_band_adapter_matches_free_function() {
    let m = 40;
    let t: Vec<f64> = (0..m).map(|j| 60.0 * j as f64 / (m - 1) as f64).collect();
    let mut rng = StdRng::seed_from_u64(5);
    let data = sim_curves(30, &t, &mut rng);
    let band = fpca_tolerance_band(&data, 3, 100, 0.9, BandType::Simultaneous, 3).unwrap();
    let cfg = ExceedanceConfig::default();
    let a = band.exceedance_regions(&data, &t, &cfg).unwrap();
    let b = band_exceedance_regions(&data, &t, &band.lower, &band.upper, &cfg).unwrap();
    assert_eq!(a, b);
    assert_eq!(a.curves.len(), 30);
}

#[test]
fn conformal_anomaly_adapter_uses_conformal_flags() {
    let t = [0.0, 1.0, 2.0];
    let data = from_rows(&[vec![0.0, 3.0, 0.0], vec![0.0, 0.0, 0.0]]);
    let anomaly = ConformalAnomalyResult {
        p_values: vec![0.5, 0.01],
        scores: vec![0.1, 9.0],
        flags: vec![false, true],
        threshold: 1.0,
    };
    let cfg = ExceedanceConfig::default();
    let res = anomaly
        .exceedance_regions(&data, &t, &[-1.0; 3], &[1.0; 3], &cfg)
        .unwrap();
    assert!(!res.curves[0].flagged && res.curves[0].any_exceedance);
    assert!(res.curves[1].flagged && !res.curves[1].any_exceedance);
    assert_eq!((res.n_flagged, res.n_with_regions), (1, 1));

    let short = from_rows(&[vec![0.0, 0.0, 0.0]]);
    assert!(matches!(
        anomaly.exceedance_regions(&short, &t, &[-1.0; 3], &[1.0; 3], &cfg),
        Err(FdarError::InvalidDimension { .. })
    ));
}

// ─── Errors ─────────────────────────────────────────────────────────────────

#[test]
fn input_validation_errors() {
    let t = [0.0, 1.0, 2.0];
    let lo = [-1.0; 3];
    let up = [1.0; 3];
    let ok = from_rows(&[vec![0.0, 0.0, 0.0]]);
    let cfg = ExceedanceConfig::default();
    let dim = |r: Result<BandExceedanceResult, FdarError>| {
        matches!(r, Err(FdarError::InvalidDimension { .. }))
    };
    let par = |r: Result<BandExceedanceResult, FdarError>| {
        matches!(r, Err(FdarError::InvalidParameter { .. }))
    };

    assert!(dim(band_exceedance_regions(
        &ok,
        &t[..2],
        &lo[..2],
        &up[..2],
        &cfg
    )));
    assert!(dim(band_exceedance_regions(&ok, &t, &lo[..2], &up, &cfg)));
    assert!(dim(band_exceedance_regions(&ok, &t, &lo, &up[..2], &cfg)));
    assert!(dim(band_exceedance_regions(
        &FdMatrix::zeros(1, 0),
        &[],
        &[],
        &[],
        &cfg
    )));

    let nan = from_rows(&[vec![0.0, f64::NAN, 0.0]]);
    assert!(par(band_exceedance_regions(&nan, &t, &lo, &up, &cfg)));
    assert!(par(band_exceedance_regions(
        &ok,
        &t,
        &[-1.0, f64::NAN, -1.0],
        &up,
        &cfg
    )));
    assert!(par(band_exceedance_regions(
        &ok,
        &t,
        &lo,
        &[1.0, 1.0, f64::INFINITY],
        &cfg
    )));
    assert!(par(band_exceedance_regions(
        &ok,
        &[0.0, f64::NAN, 2.0],
        &lo,
        &up,
        &cfg
    )));
    assert!(par(band_exceedance_regions(
        &ok,
        &[0.0, 2.0, 1.0],
        &lo,
        &up,
        &cfg
    )));
    assert!(par(band_exceedance_regions(
        &ok,
        &[0.0, 1.0, 1.0],
        &lo,
        &up,
        &cfg
    )));
    assert!(par(band_exceedance_regions(
        &ok,
        &t,
        &[-1.0, 2.0, -1.0],
        &up,
        &cfg
    )));

    let mut bad = ExceedanceConfig { min_duration: -1.0 };
    assert!(par(band_exceedance_regions(&ok, &t, &lo, &up, &bad)));
    bad.min_duration = f64::NAN;
    assert!(par(band_exceedance_regions(&ok, &t, &lo, &up, &bad)));
}
