//! The steps of the partial conformal sets against hand calculations and definitions (GH #134).

#![allow(clippy::field_reassign_with_default)]

use super::fragmented::{masked_pointwise, masked_simultaneous, MaskedKernel};
use super::*;
use std::f64::consts::PI;

fn close(a: &[f64], b: &[f64], tol: f64, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}");
    for (j, (x, y)) in a.iter().zip(b).enumerate() {
        let same = x == y || (x - y).abs() <= tol * (1.0 + y.abs());
        assert!(same, "{what} {j}: {x} instead of {y}");
    }
}

fn grid(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1) as f64).collect()
}

fn parameter(e: &FdarError) -> &'static str {
    match e {
        FdarError::InvalidParameter { parameter, .. }
        | FdarError::InvalidDimension { parameter, .. } => parameter,
        other => panic!("{other}"),
    }
}

/// Curves with one bump of height 1 + 0.1 i, warped by powers of t.
fn curves(n: usize, m: usize) -> (FdMatrix, Vec<f64>) {
    let bump = |s: f64| (-((s - 0.4) / 0.15).powi(2) / 2.0).exp() + s;
    let mut x = FdMatrix::zeros(n, m);
    for i in 0..n {
        let power = 0.8 + 0.4 * ((i * 7) % n) as f64 / n as f64;
        for (j, t) in grid(m).iter().enumerate() {
            x[(i, j)] = (1.0 + 0.1 * i as f64) * bump(t.powf(power));
        }
    }
    (x, grid(m).iter().map(|&s| bump(s)).collect())
}

fn config(alpha: f64) -> PartialConformalConfig {
    let mut cfg = PartialConformalConfig::default();
    cfg.alpha = alpha;
    cfg.n_phase_radii = 3;
    cfg
}

// ─── Kernel, distances, bandwidth ───────────────────────────────────────────

#[test]
fn kernel_weights_by_hand() {
    // Relative to the nearest curve other than the curve itself: exp(-(d^2 - 1) / (2 h^2))
    let w = kernel_row(&[0.0, 1.0, 2.0], 0, 2.0);
    close(&w, &[0.0, 1.0, (-3.0f64 / 8.0).exp()], 1e-14, "weight");
    // Far away curves do not underflow.
    let w = kernel_row(&[100.0, 0.0, 101.0], 1, 10.0);
    close(&w, &[1.0, 0.0, (-201.0f64 / 200.0).exp()], 1e-13, "weight");
}

#[test]
fn bandwidth_is_the_median_distance() {
    let symmetric = |upper: &[f64], n: usize| {
        let mut d = vec![0.0; n * n];
        let mut values = upper.iter();
        for i in 0..n {
            for j in (i + 1)..n {
                d[i * n + j] = *values.next().unwrap();
                d[j * n + i] = d[i * n + j];
            }
        }
        d
    };
    let odd = symmetric(&[4.0, 1.0, 2.0], 3);
    assert_eq!(resolve_bandwidth(&odd, 3, None).unwrap(), 2.0);
    let even = symmetric(&[6.0, 1.0, 5.0, 3.0, 2.0, 4.0], 4);
    assert_eq!(resolve_bandwidth(&even, 4, None).unwrap(), 3.5);
    assert_eq!(resolve_bandwidth(&[0.0; 9], 3, None).unwrap(), 1.0);
    assert_eq!(resolve_bandwidth(&odd, 3, Some(7.0)).unwrap(), 7.0);
}

/// The candidates are quantiles of the positive distances between the held-out curves: here 1, ..., 6 at the
/// positions 0.25, 0.5, 1, 1.5, 2.5, 3.5 and 5, rounded.
#[test]
fn default_bandwidth_candidates_by_hand() {
    #[rustfmt::skip]
    let d = [
        0.0, 6.0, 0.0, 1.0, 0.0,
        6.0, 0.0, 3.0, 0.0, 2.0,
        0.0, 3.0, 0.0, 5.0, 0.0,
        1.0, 0.0, 5.0, 0.0, 4.0,
        0.0, 2.0, 0.0, 4.0, 0.0,
    ];
    let c = default_candidates(&d, 5).unwrap();
    assert_eq!(c, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert!(default_candidates(&[0.0; 9], 3).is_err());
    // 15 distances 1, ..., 15: positions 0.7, 1.4, 2.8, 4.2, 7, 9.8 and 14 from 0
    let mut d = vec![0.0; 36];
    let pairs = (0..6).flat_map(|i| (i + 1..6).map(move |j| i * 6 + j));
    for (value, at) in (1..16).zip(pairs) {
        d[at] = f64::from(value);
    }
    let c = default_candidates(&d, 6).unwrap();
    assert_eq!(c, [2.0, 4.0, 5.0, 8.0, 11.0, 15.0]);
}

#[test]
fn distances_between_known_functions() {
    let t = grid(101);
    let all = PartialObservation::Prefix(101);
    let distance = |f: &dyn Fn(f64) -> f64, g: &dyn Fn(f64) -> f64, kind| {
        let mut cfg = config(0.1);
        cfg.distance = kind;
        let rows: Vec<Vec<f64>> = vec![
            t.iter().map(|&s| f(s)).collect(),
            t.iter().map(|&s| g(s)).collect(),
        ];
        let d = pattern_distances(&all, &t, &rows, &cfg);
        assert!(d[0] == 0.0 && d[3] == 0.0 && d[1] == d[2]);
        d[1]
    };
    use PartialPredictorDistance::{Elastic, Srsf, L2};
    // 4 t and t + 2: L2 distance sqrt(int (3 t - 2)^2) = 1, square root slopes 2 and 1
    let (f, g) = (|s: f64| 4.0 * s, |s: f64| s + 2.0);
    for kind in [L2, Srsf, Elastic] {
        let d = distance(&f, &g, kind);
        assert!((d - 1.0).abs() < 1e-3, "{kind:?}: {d}");
    }
    // t^2 is a warped t: elastic distance 0, SRSF distance sqrt(int (1 - sqrt(2 t))^2) = sqrt(2 - 4 sqrt(2) / 3)
    let (f, g) = (|s: f64| s, |s: f64| s * s);
    let srsf = (2.0 - 4.0 * 2.0f64.sqrt() / 3.0).sqrt();
    let l2 = (1.0f64 / 30.0).sqrt();
    assert!((distance(&f, &g, L2) - l2).abs() < 1e-4);
    assert!((distance(&f, &g, Srsf) - srsf).abs() < 5e-3);
    assert!(distance(&f, &g, Elastic) < 0.05);
}

#[test]
fn values_between_grid_points_are_interpolated() {
    let (x, y) = ([0.0, 1.0, 3.0], [0.0, 2.0, 10.0]);
    for (t, value) in [(0.0, 0.0), (0.5, 1.0), (1.0, 2.0), (2.0, 6.0), (3.0, 10.0)] {
        assert!((lin_interp(&x, &y, t) - value).abs() < 1e-14, "{t}");
    }
}

#[test]
fn standard_deviations_of_the_columns() {
    let x = FdMatrix::from_column_major(vec![1.0, 2.0, 6.0, -1.0, -1.0, -1.0], 3, 2).unwrap();
    close(&pointwise_sd(&x), &[7.0f64.sqrt(), 0.0], 1e-15, "sd");
    let two = FdMatrix::from_column_major(vec![1.0, 3.0], 2, 1).unwrap();
    close(&pointwise_sd(&two), &[2.0f64.sqrt()], 1e-15, "sd");
    let one = FdMatrix::from_column_major(vec![5.0], 1, 1).unwrap();
    assert_eq!(pointwise_sd(&one), [0.0]);
    // The floor is 5 % of the largest one; without variance the scale is 1.
    close(&floored_scale(&[2.0, 0.01]), &[2.0, 0.1], 1e-15, "scale");
    assert_eq!(floored_scale(&[0.0, 0.0]), [1.0, 1.0]);
}

#[test]
fn ranks_agree_with_conformal_rank() {
    for n in 1..=300usize {
        for percent in 1..=99 {
            let alpha = percent as f64 / 100.0;
            let k = ((n + 1) * (100 - percent)).div_ceil(100);
            match rank_threshold(n, alpha) {
                Ok(rank) => assert_eq!(rank, k, "n {n}, alpha {alpha}"),
                Err(_) => assert_eq!(k, n + 1, "n {n}, alpha {alpha}"),
            }
        }
    }
}

// ─── Amplitude sets ─────────────────────────────────────────────────────────

#[test]
fn affine_interval_in_degenerate_cases() {
    // All scores are 0: only the center itself is accepted.
    let (lo, hi) = affine_conformal_interval(&[0.0; 4], &[0.0; 4], 0.0, 2);
    assert!(lo.abs() < 1e-11 && hi.abs() < 1e-11, "{lo} {hi}");
    // Scores of 0.1 around -1
    let (lo, hi) = affine_conformal_interval(&[0.1, -0.1, 0.1], &[0.0; 3], -1.0, 1);
    assert!(
        (lo + 1.1).abs() < 1e-11 && (hi + 0.9).abs() < 1e-11,
        "{lo} {hi}"
    );
}

/// Three calibration curves and the new one, all at the same distance. The fit of a curve without itself is
/// the mean of the others and y, so its score is `|y_i - m_i - (y - m_i) / 3|` with the mean `m_i` of the
/// other two calibration values.
#[test]
fn amplitude_bands_by_hand_with_equal_weights() {
    let dist = [1.0; 16];
    let nw = NwWeights::new(&dist, 3, 1.0);
    let y = FdMatrix::from_column_major(vec![0.0, 3.0, 6.0, 3.0, 1.0, -1.0], 3, 2).unwrap();
    let sigma = [1.0, 2.0];
    // First point, center 3: the scores 3 + y/3, |1 - y/3| and |5 - y/3| are below |y - 3| for y > 9 or
    // y < 0, y != 3, and y > 6 or y < -3.
    let (center, lower, upper) = amplitude_band(&y, &nw, 3);
    close(&center, &[3.0, 1.0], 1e-14, "center");
    close(&lower, &[-3.0, -3.0], 1e-11, "lower");
    close(&upper, &[9.0, 5.0], 1e-11, "upper");
    // Simultaneous: the bounds of the curves are 4/3 |y_i - m_i| / sigma, at most: 6, 0 and 6.
    for (k, r) in [(1, 0.0), (2, 6.0), (3, 6.0)] {
        let band = simultaneous_band(&y, &nw, k, &sigma);
        assert!((band.radius.unwrap() - r).abs() < 1e-13);
        close(&band.lower, &[3.0 - r, 1.0 - 2.0 * r], 1e-13, "lower");
        close(&band.upper, &[3.0 + r, 1.0 + 2.0 * r], 1e-13, "upper");
    }
}

#[test]
fn masked_bands_by_hand() {
    let dist = [1.0; 16];
    let kernel = MaskedKernel::new(&dist, 3, 1.0);
    let y = FdMatrix::from_column_major(vec![0.0, 3.0, 6.0, 1.0, f64::NAN, 5.0], 3, 2).unwrap();
    // First point as above. At the second one two curves are too few for alpha = 0.25.
    let band = masked_pointwise(&y, &kernel, 0.25);
    close(&band.center, &[3.0, 3.0], 1e-14, "center");
    close(&band.lower, &[-3.0, f64::NEG_INFINITY], 1e-11, "lower");
    close(&band.upper, &[9.0, f64::INFINITY], 1e-11, "upper");
    // Curve 0: residuals without y are -4.5 and -4, with y = center -4 and -3; the weight of y is 1/3 and
    // 1/2, so with scales 1 and 2 the bound is max(4.5, 4 / (1 - 1/2)) = 8. Curve 2 is its mirror image.
    for (k, r) in [(1, 0.0), (2, 8.0), (3, 8.0)] {
        let band = masked_simultaneous(&y, &kernel, k, &[1.0, 2.0]);
        assert!(
            (band.radius.unwrap() - r).abs() < 1e-13,
            "{:?}",
            band.radius
        );
        close(&band.lower, &[3.0 - r, 3.0 - 2.0 * r], 1e-13, "lower");
        close(&band.upper, &[3.0 + r, 3.0 + 2.0 * r], 1e-13, "upper");
    }
}

/// Weights as powers of 2: `d^2 = k ln 2` and `2 h^2 = 1` give `2^-k`.
#[test]
fn masked_bound_with_a_small_weight_of_the_new_curve() {
    let d = |k: f64| (k * std::f64::consts::LN_2).sqrt();
    let far = d(200.0);
    #[rustfmt::skip]
    let dist = [
        0.0, 0.0, far, d(3.0), // neighbour: curve 1; the new curve has weight 1/8
        0.0, 0.0, far, far,    // neighbour: curve 0
        far, 0.0, 0.0, far,    // neighbour: curve 1
        far, far, 0.0, 0.0,    // the center is the value of curve 2
    ];
    let kernel = MaskedKernel::new(&dist, 3, 0.5f64.sqrt());
    let y = FdMatrix::from_column_major(vec![1.0, 0.0, 10.0], 3, 1).unwrap();
    // Curve 0: residual 1 without y; with y = center only |1 - 10/9| = 1/9, which gives 1/8. The bound is the
    // larger one. The others: 1 and 10. All in units of 2.
    for (k, r) in [(1, 0.5), (2, 0.5), (3, 5.0)] {
        let band = masked_simultaneous(&y, &kernel, k, &[2.0]);
        assert!(
            (band.radius.unwrap() - r).abs() < 1e-13,
            "{k}: {:?}",
            band.radius
        );
        close(&band.center, &[10.0], 1e-13, "center");
        close(&band.lower, &[10.0 - 2.0 * r], 1e-13, "lower");
    }
}

/// At the second point only curves are observed whose weight for the new one underflows to 0.
#[test]
fn a_point_without_a_center_has_no_bounds() {
    #[rustfmt::skip]
    let dist = [
        0.0, 1.0, 1.0, 1.0,
        1.0, 0.0, 1.0, 1.0,
        1.0, 1.0, 0.0, 1.0,
        100.0, 100.0, 1.0, 0.0,
    ];
    let kernel = MaskedKernel::new(&dist, 3, 0.1);
    let y = FdMatrix::from_column_major(vec![0.0, 1.0, 2.0, 0.0, 1.0, f64::NAN], 3, 2).unwrap();
    let band = masked_pointwise(&y, &kernel, 0.5);
    assert!(band.center[1].is_nan() && band.center[0] == 2.0);
    assert_eq!(
        (band.lower[1], band.upper[1]),
        (f64::NEG_INFINITY, f64::INFINITY)
    );
    assert!(band.lower[0].is_finite() && band.upper[0].is_finite());
    let band = masked_simultaneous(&y, &kernel, 1, &[1.0, 1.0]);
    assert!(band.radius.unwrap().is_finite() && band.lower[0].is_finite());
    assert_eq!(
        (band.lower[1], band.upper[1]),
        (f64::NEG_INFINITY, f64::INFINITY)
    );
    // The curves observed there have no finite score.
    let band = masked_simultaneous(&y, &kernel, 2, &[1.0, 1.0]);
    assert_eq!(band.radius, Some(f64::INFINITY));
}

#[test]
fn a_warped_value_needs_both_neighbours() {
    use super::fragmented::response_support;
    let t = [0.0, 1.0, 2.0, 3.0];
    let observed = [true, true, false, true];
    let gamma = [0.5, 1.5, 2.5, 3.0];
    assert_eq!(
        response_support(&t, &observed, &gamma),
        [true, false, false, true]
    );
}

// ─── Phase sets ─────────────────────────────────────────────────────────────

#[test]
fn square_root_slopes_and_angles() {
    let t = grid(11);
    // The norm is 1 whatever the slope; a constant has no direction.
    let line: Vec<f64> = t.iter().map(|s| 9.0 * s).collect();
    close(&unit_psi(&line, &t), &[1.0; 11], 1e-14, "psi");
    assert_eq!(unit_psi(&[2.0; 11], &t), [0.0; 11]);
    for (value, angle) in [(1.0, 0.0), (0.5, PI / 3.0), (-1.0, PI)] {
        let d = sphere_dist(&[1.0; 11], &[value; 11], &t);
        assert!((d - angle).abs() < 1e-7, "{value}: {d}");
    }
    // The square of sqrt(2 t) is linear, so its integral t^2 is exact.
    let psi: Vec<f64> = t.iter().map(|s| (2.0 * s).sqrt()).collect();
    let squares: Vec<f64> = t.iter().map(|s| s * s).collect();
    close(&psi_to_warp(&psi, &t), &squares, 1e-14, "warp");
    let (lo, hi) = envelope(&[vec![0.0, 2.0], vec![-1.0, 3.0], vec![1.0, 2.5]], 2);
    assert_eq!((lo, hi), (vec![-1.0, 2.0], vec![1.0, 3.0]));
}

/// One calibration warp y that is exactly the fit `(1 - b) m + b g` for the trial warp g: its score is 0, below the
/// score of g, so g is rejected with rank 1 and accepted with rank 2.
#[test]
fn a_trial_warp_enters_the_fits_with_its_weight() {
    let time = grid(41);
    let m: Vec<f64> = time.iter().map(|s| s * s).collect();
    let g: Vec<f64> = time.iter().map(|s| s.sqrt()).collect();
    let center: Vec<f64> = time.iter().map(|s| s.powf(0.49)).collect();
    let fit = |b: f64| -> Vec<f64> {
        m.iter()
            .zip(&g)
            .map(|(m, g)| (1.0 - b) * m + b * g)
            .collect()
    };
    let state = |b: f64, y: Vec<f64>, k: usize| PhaseState {
        y: FdMatrix::from_column_major(y, 1, 41).unwrap(),
        m: FdMatrix::from_column_major(m.clone(), 1, 41).unwrap(),
        b: vec![b],
        time: time.clone(),
        t0: 0.0,
        span: 1.0,
        center: center.clone(),
        k,
    };
    for b in [0.0, 0.25, 0.7] {
        assert!(!phase_accept(&state(b, fit(b), 1), &g), "b {b}");
        assert!(phase_accept(&state(b, fit(b), 2), &g), "b {b}");
        assert!(phase_accept(&state(b, fit(b + 0.1), 1), &g), "b {b}");
        // The center has the score 0.
        assert!(phase_accept(&state(b, fit(b), 1), &center), "b {b}");
    }
}

/// With a rank above the number of curves every trial warp is accepted: the center, the calibration warps, and
/// for each of them the steps `l / n` of 1.5 times the largest distance.
#[test]
fn trial_warps_of_the_phase_set() {
    let time = grid(201);
    let warps: Vec<Vec<f64>> = [0.85, 1.2]
        .iter()
        .map(|&p: &f64| time.iter().map(|s| s.powf(p)).collect())
        .collect();
    let y = FdMatrix::from_column_major((0..402).map(|k| warps[k % 2][k / 2]).collect(), 2, 201);
    let state = PhaseState {
        y: y.unwrap(),
        m: FdMatrix::zeros(2, 201),
        b: vec![0.0; 2],
        time: time.clone(),
        t0: 0.0,
        span: 1.0,
        center: time.clone(),
        k: 3,
    };
    let (accepted, radius) = phase_trials(&state, 2);
    assert_eq!(accepted.len(), 1 + 2 + 2 * 2);
    // Angle between 1 and sqrt(p) t^((p - 1) / 2): arccos(2 sqrt(p) / (p + 1))
    let angle = |p: f64| (2.0 * p.sqrt() / (p + 1.0)).acos();
    let r_max = 1.5 * angle(1.2);
    let to_center = |g: &[f64]| sphere_dist(&[1.0; 201], &unit_psi(g, &time), &time);
    assert!((radius - r_max).abs() < 0.02 * r_max, "{radius} {r_max}");
    let expected = [
        0.0,
        angle(0.85),
        angle(1.2),
        r_max / 2.0,
        r_max,
        r_max / 2.0,
        r_max,
    ];
    for (g, r) in accepted.iter().zip(expected) {
        assert!(
            (to_center(g) - r).abs() < 0.03 * r_max,
            "{} {r}",
            to_center(g)
        );
        assert!(g[0] == 0.0 && (g[200] - 1.0).abs() < 1e-14);
    }
}

// ─── The whole prediction ───────────────────────────────────────────────────

/// The time axis has no meaning for the sets: on `10 + 5 t` the amplitude sets are the same and the warps are
/// `10 + 5 gamma`. Distances of curves in L2 get the factor sqrt(5).
#[test]
fn shifted_and_stretched_time_axis() {
    let (x, tmpl) = curves(12, 25);
    let (new, _) = curves(5, 25);
    let (t, cfg) = (grid(25), config(0.2));
    let map = |v: &[f64]| -> Vec<f64> { v.iter().map(|s| 10.0 + 5.0 * s).collect() };
    let shifted = map(&t);
    let fit = |t: &[f64]| partial_conformal_fit_with_template(&x, t, &tmpl, &cfg).unwrap();
    let (a, b) = (fit(&t), fit(&shifted));
    let new = new.row(3);
    let times = [0.1, 0.33, 0.5];
    let sparse: Vec<f64> = times.iter().map(|&s| lin_interp(&t, &new, s)).collect();
    let pieces = PartialObservation::Fragments(vec![(0, 5), (9, 15)]);
    let mut values = new[..6].to_vec();
    values.extend(&new[9..16]);
    let cases = [
        (
            PartialObservation::Prefix(12),
            PartialObservation::Prefix(12),
            new[..12].to_vec(),
            t[11],
        ),
        (pieces.clone(), pieces, values, t[15]),
        (
            PartialObservation::Sparse(times.to_vec()),
            PartialObservation::Sparse(map(&times)),
            sparse,
            0.5,
        ),
    ];
    for (on_a, on_b, values, end) in cases {
        let p = partial_conformal_predict_observed(&a, &on_a, &values, &cfg).unwrap();
        let q = partial_conformal_predict_observed(&b, &on_b, &values, &cfg).unwrap();
        let is_sparse = matches!(on_a, PartialObservation::Sparse(_));
        let factor = if is_sparse { 1.0 } else { 5.0f64.sqrt() };
        assert!((q.bandwidth / p.bandwidth - factor).abs() < 1e-10);
        assert_eq!((p.observed_end, q.observed_end), (end, 10.0 + 5.0 * end));
        close(&q.weights, &p.weights, 1e-10, "weight");
        close(&q.amplitude_center, &p.amplitude_center, 1e-10, "center");
        close(&q.amplitude_lower, &p.amplitude_lower, 1e-9, "lower");
        close(&q.amplitude_upper, &p.amplitude_upper, 1e-9, "upper");
        close(
            &q.phase_center,
            &map(&p.phase_center),
            1e-10,
            "phase center",
        );
        close(&q.phase_lower, &map(&p.phase_lower), 1e-9, "phase lower");
        close(&q.phase_upper, &map(&p.phase_upper), 1e-9, "phase upper");
        assert!((q.phase_radius - p.phase_radius).abs() < 1e-7);
        let windows = |p: &PartialConformalPrediction| {
            let all = p.fragment_registrations.iter().chain([&p.registration]);
            all.map(|r| (r.start_index, r.end_index))
                .collect::<Vec<_>>()
        };
        assert_eq!(windows(&p), windows(&q));
        for power in [0.02, 0.5, 0.9, 1.0, 1.1, 2.0, 30.0] {
            let g: Vec<f64> = t.iter().map(|s| s.powf(power)).collect();
            let accepted = p.phase_set_contains(&g).unwrap();
            assert_eq!(accepted, q.phase_set_contains(&map(&g)).unwrap(), "{power}");
        }
        assert!(p.phase_set_contains(&p.phase_center).unwrap());
    }
}

/// The default bandwidth is the median distance of all curves including the new one.
#[test]
fn default_bandwidth_includes_the_new_curve() {
    let (x, tmpl) = curves(6, 15);
    let (t, cfg) = (grid(15), config(0.3));
    let model = partial_conformal_fit_with_template(&x, &t, &tmpl, &cfg).unwrap();
    let new = [9.0, -4.0];
    let obs = PartialObservation::Sparse(vec![t[2], t[9]]);
    let p = partial_conformal_predict_observed(&model, &obs, &new, &cfg).unwrap();
    let mut points: Vec<[f64; 2]> = (0..6).map(|i| [x[(i, 2)], x[(i, 9)]]).collect();
    points.push(new);
    let mut d = Vec::new();
    for i in 0..7 {
        for j in 0..i {
            d.push((points[i][0] - points[j][0]).hypot(points[i][1] - points[j][1]));
        }
    }
    d.sort_by(f64::total_cmp);
    assert!(
        (p.bandwidth - d[10]).abs() < 1e-12,
        "{} {}",
        p.bandwidth,
        d[10]
    );
}

/// Every fragment is matched with at least half of its own length, and at least 2 of the m points. The result
/// for the longest one is returned, the first of several.
#[test]
fn fragments_are_registered_one_by_one() {
    let (x, tmpl) = curves(6, 25);
    // Not on [0, 1], and with ratios of the ends that have another order than the lengths
    let t: Vec<f64> = grid(25).iter().map(|s| 1.0 + 5.0 * s).collect();
    let cfg = config(0.3);
    let model = partial_conformal_fit_with_template(&x, &t, &tmpl, &cfg).unwrap();
    let row = x.row(4);
    let pieces = [(0usize, 3usize), (6, 12), (14, 20), (22, 24)];
    let values: Vec<f64> = pieces
        .iter()
        .flat_map(|&(a, b)| row[a..=b].to_vec())
        .collect();
    let match_piece = |values: &[f64], times: &[f64], min_span: f64| {
        let mut c = PartialMatchConfig::default();
        c.min_span = min_span;
        elastic_partial_match(values, &tmpl, times, &t, &c).unwrap()
    };
    let expected: Vec<PartialMatchResult> = pieces
        .iter()
        .map(|&(a, b)| {
            let half = (b - a) as f64 / 48.0;
            match_piece(&row[a..=b], &t[a..=b], half.max(2.0 / 25.0))
        })
        .collect();
    let obs = PartialObservation::Fragments(pieces.to_vec());
    let p = partial_conformal_predict_observed(&model, &obs, &values, &cfg).unwrap();
    let windows = |r: &[PartialMatchResult]| -> Vec<(usize, usize)> {
        r.iter().map(|r| (r.start_index, r.end_index)).collect()
    };
    assert_eq!(windows(&p.fragment_registrations), windows(&expected));
    for (a, b) in p.fragment_registrations.iter().zip(&expected) {
        assert!((a.distance - b.distance).abs() < 1e-12);
        close(&a.gamma, &b.gamma, 1e-12, "gamma");
    }
    assert_eq!(p.registration, p.fragment_registrations[1]);
    assert!(p.full_registration.is_none());

    // The same for a prefix, for points in time, and for the whole curve
    let p = partial_conformal_predict(&model, &row[..13], &cfg).unwrap();
    assert_eq!(p.registration, match_piece(&row[..13], &t[..13], 0.25));
    let times = [t[4], t[6], t[9], t[16]];
    let at_times: Vec<f64> = times.iter().map(|&s| lin_interp(&t, &row, s)).collect();
    let sparse = PartialObservation::Sparse(times.to_vec());
    let p = partial_conformal_predict_observed(&model, &sparse, &at_times, &cfg).unwrap();
    assert_eq!(p.registration, match_piece(&at_times, &times, 0.25));
    let near = [t[4], t[5]];
    let sparse = PartialObservation::Sparse(near.to_vec());
    let p = partial_conformal_predict_observed(&model, &sparse, &row[4..6], &cfg).unwrap();
    assert_eq!(p.registration, match_piece(&row[4..6], &near, 2.0 / 25.0));
    let p = partial_conformal_predict(&model, &row, &cfg).unwrap();
    assert_eq!(
        (p.registration.start_index, p.registration.end_index),
        (0, 24)
    );
    assert!(p.full_registration.is_some());
}

/// The held-out curves give the bandwidth with the smallest mean width, the first of several.
#[test]
fn bandwidth_with_the_smallest_width_is_selected() {
    let (x, tmpl) = curves(16, 15);
    let t = grid(15);
    let mut cfg = config(0.4);
    cfg.tuning_fraction = Some(0.5);
    let model = partial_conformal_fit_with_template(&x, &t, &tmpl, &cfg).unwrap();
    assert_eq!(model.tuning_data.nrows(), 8);
    for mut candidates in [vec![1e-3, 0.3, 1e3], vec![1e3, 0.3, 1e-3]] {
        candidates.push(candidates[0]);
        cfg.bandwidth_candidates = candidates.clone();
        let p = partial_conformal_predict(&model, &x.row(2)[..8], &cfg).unwrap();
        let s = p.bandwidth_selection.expect("curves were held out");
        assert_eq!((s.candidates.clone(), s.n_tuning), (candidates.clone(), 8));
        let least = s.mean_width.iter().copied().fold(f64::INFINITY, f64::min);
        let first = s.mean_width.iter().position(|&w| w == least).unwrap();
        assert_eq!(
            (s.bandwidth, p.bandwidth),
            (candidates[first], candidates[first])
        );
        assert!(
            s.mean_width.iter().any(|&w| w > least + 1e-6),
            "{:?}",
            s.mean_width
        );
    }
}

// ─── Checks of the input ────────────────────────────────────────────────────

#[test]
fn limits_of_the_options() {
    let good = PartialConformalConfig::default();
    assert!(validate_config(&good).is_ok());
    type Change = Box<dyn Fn(&mut PartialConformalConfig, f64)>;
    let set = |f: fn(&mut PartialConformalConfig, f64)| -> Change { Box::new(f) };
    #[rustfmt::skip]
    let cases: Vec<(&str, Change, Vec<f64>, Vec<f64>)> = vec![
        ("alpha", set(|c, v| c.alpha = v), vec![1e-9, 0.99], vec![0.0, 1.0, -0.1, 1.1]),
        ("bandwidth", set(|c, v| c.bandwidth = Some(v)), vec![1e-9], vec![0.0, -1.0, f64::INFINITY]),
        ("lambda", set(|c, v| c.lambda = v), vec![0.0, 2.0], vec![-1.0, f64::INFINITY]),
        ("min_reference_observed", set(|c, v| c.min_reference_observed = v), vec![1.0, 0.1], vec![0.0, 1.1]),
        ("tuning_fraction", set(|c, v| c.tuning_fraction = Some(v)), vec![0.5], vec![0.0, 1.0, -0.5]),
        ("bandwidth_candidates", set(|c, v| c.bandwidth_candidates = vec![1.0, v]), vec![2.0], vec![0.0, -1.0, f64::INFINITY]),
    ];
    for (name, change, valid, invalid) in cases {
        for v in valid {
            let mut c = good.clone();
            change(&mut c, v);
            assert!(validate_config(&c).is_ok(), "{name} = {v}");
        }
        for v in invalid.into_iter().chain([f64::NAN]) {
            let mut c = good.clone();
            change(&mut c, v);
            let e = validate_config(&c).expect_err(name);
            assert_eq!(parameter(&e), name, "{v}");
        }
    }
}

#[test]
fn limits_of_the_observation_pattern() {
    use PartialObservation::{Fragments, Prefix, Sparse};
    use PartialPredictorDistance::{Elastic, L2};
    let t = grid(10);
    let n_values = |obs: PartialObservation, kind| -> Option<usize> {
        validate_pattern(&obs, None, &t, kind).ok()?;
        Some(pattern_len(&obs, &t, kind).unwrap())
    };
    assert_eq!(n_values(Prefix(2), L2), Some(2));
    assert_eq!(n_values(Prefix(10), L2), Some(10));
    assert!(n_values(Prefix(1), L2).is_none() && n_values(Prefix(11), L2).is_none());
    // At least 2 points per fragment, 3 for the elastic distance, in order and inside the grid
    assert_eq!(
        n_values(Fragments(vec![(0, 1), (2, 4), (8, 9)]), L2),
        Some(7)
    );
    assert_eq!(n_values(Fragments(vec![(0, 2), (3, 5)]), Elastic), Some(6));
    assert!(n_values(Fragments(vec![(0, 1), (3, 5)]), Elastic).is_none());
    for bad in [
        vec![],
        vec![(1, 1)],
        vec![(3, 2)],
        vec![(0, 3), (3, 5)],
        vec![(5, 7), (1, 3)],
        vec![(8, 10)],
    ] {
        assert!(n_values(Fragments(bad.clone()), L2).is_none(), "{bad:?}");
    }
    assert_eq!(n_values(Sparse(vec![0.0, 1.0]), L2), Some(2));
    for bad in [
        vec![],
        vec![0.5],
        vec![0.5, 0.5],
        vec![0.5, 0.2],
        vec![-0.1, 0.5],
        vec![0.5, 1.1],
        vec![0.5, f64::NAN],
    ] {
        assert!(n_values(Sparse(bad.clone()), L2).is_none(), "{bad:?}");
    }
    let e = validate_pattern(&Prefix(11), None, &t, L2)
        .unwrap_err()
        .to_string();
    assert!(e.contains("between 2 and 10"), "{e}");
}

#[test]
fn reference_curves_need_the_given_share_of_points() {
    use super::fragmented::validate_reference_support;
    let mut cfg = config(0.1);
    // 5 of 10 points are half of them.
    let mut x = FdMatrix::zeros(1, 10);
    (0..5).for_each(|j| x[(0, 2 * j)] = f64::NAN);
    assert!(validate_reference_support(&x, &cfg).is_ok());
    cfg.min_reference_observed = 0.51;
    assert!(validate_reference_support(&x, &cfg).is_err());
}

#[test]
fn smallest_numbers_of_curves_and_points() {
    let (x, tmpl) = curves(4, 3);
    let cfg = config(0.5);
    let t = grid(3);
    let rows = |n: usize| select_rows(&x, &(0..n).collect::<Vec<_>>());
    let with_template = |n| partial_conformal_fit_with_template(&rows(n), &t, &tmpl, &cfg);
    assert!(with_template(2).is_ok());
    assert_eq!(parameter(&with_template(1).unwrap_err()), "calibration");
    assert!(partial_conformal_fit(&rows(4), &t, &cfg).is_ok());
    assert_eq!(
        parameter(&partial_conformal_fit(&rows(3), &t, &cfg).unwrap_err()),
        "data"
    );
    // Tuning needs 4 calibration curves.
    let mut tuned = cfg.clone();
    tuned.tuning_fraction = Some(0.5);
    assert!(partial_conformal_fit_with_template(&rows(4), &t, &tmpl, &tuned).is_ok());
    let e = partial_conformal_fit_with_template(&rows(3), &t, &tmpl, &tuned).unwrap_err();
    assert_eq!(parameter(&e), "calibration");
    // Three grid points, as many as columns
    let (two, tmpl2) = curves(4, 2);
    let e = partial_conformal_fit_with_template(&two, &grid(2), &tmpl2, &cfg).unwrap_err();
    assert_eq!(parameter(&e), "argvals");
    let e = partial_conformal_fit_with_template(&x, &grid(4), &curves(4, 4).1, &cfg).unwrap_err();
    assert_eq!(parameter(&e), "argvals");
    // Residual scales need 3 curves.
    let obs = PartialObservation::Prefix(2);
    let scale = |n| residual_sd_scale(&rows(n), &rows(n), &t, &obs, &cfg, "scale");
    assert!(scale(3).is_ok() && scale(2).is_err());
}
