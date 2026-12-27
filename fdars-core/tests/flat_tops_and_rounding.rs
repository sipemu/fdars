//! Flat-topped peaks, inflections on straight parts, warps from small ψ, the place of peaks and smoothing
//! parameters that are not finite (GH #144 and #174). The references are brute-force definitions and
//! closed forms.

use fdars_core::error::FdarError;
use fdars_core::function_on_scalar::fosr;
use fdars_core::function_on_scalar_2d::{fosr_2d, Grid2d};
use fdars_core::landmark::{detect_landmarks, Landmark, LandmarkKind};
use fdars_core::matrix::FdMatrix;
use fdars_core::scalar_on_function::{variable_selection, VarSelectConfig, VarSelectPenalty};
use fdars_core::seasonal::{
    detect_peaks, estimate_period_acf, estimate_period_acf_refined, Peak as SeasonalPeak,
};
use fdars_core::warping::{psi_to_gam, try_psi_to_gam};
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::f64::consts::PI;
use LandmarkKind::{Inflection, Peak, Valley};

fn even(m: usize) -> Vec<f64> {
    (0..m).map(|i| i as f64 / (m - 1) as f64).collect()
}

fn integers(m: usize) -> Vec<f64> {
    (0..m).map(|i| i as f64).collect()
}

fn found(curve: &[f64], t: &[f64], kind: LandmarkKind) -> Vec<f64> {
    let landmarks = detect_landmarks(curve, t, kind, 0.0);
    landmarks.iter().map(|l| l.position).collect()
}

fn seasonal(curve: &[f64], t: &[f64], min_prominence: Option<f64>) -> Vec<SeasonalPeak> {
    let data = FdMatrix::from_column_major(curve.to_vec(), 1, curve.len()).unwrap();
    detect_peaks(&data, t, None, min_prominence, false, None)
        .peaks
        .remove(0)
}

fn times(curve: &[f64], t: &[f64]) -> Vec<f64> {
    seasonal(curve, t, None).iter().map(|p| p.time).collect()
}

/// First and last point of every stretch of equal values that is above the values on both sides.
fn tops_by_definition(y: &[f64]) -> Vec<(usize, usize)> {
    let m = y.len();
    let mut tops = Vec::new();
    for a in 1..m - 1 {
        for b in a..m - 1 {
            let level = y[a..=b].iter().all(|&v| v == y[a]);
            if level && y[a - 1] < y[a] && y[b + 1] < y[a] {
                tops.push((a, b));
            }
        }
    }
    tops
}

fn random_steps(rng: &mut StdRng, m: usize) -> Vec<f64> {
    (0..m).map(|_| f64::from(rng.gen_range(0..4))).collect()
}

#[test]
fn a_flat_top_is_one_peak_in_its_middle() {
    let cases: [(&[f64], &[f64]); 9] = [
        (&[0., 1., 2., 2., 1., 0.], &[2.5]),
        (&[0., 1., 2., 2., 2., 1., 0.], &[3.0]),
        (&[0., 2., 0., 2., 2., 0.], &[1.0, 3.5]),
        (&[0., 1., 1., 2., 0.], &[3.0]),
        (&[0., 1., 1., 1., 2., 3.], &[]),
        (&[2., 2., 1., 0.], &[]),
        (&[0., 1., 2., 2.], &[]),
        (&[0., 1., 2., 2., 2.], &[]),
        (&[1., 1., 1., 1.], &[]),
    ];
    for (curve, expected) in cases {
        let t = integers(curve.len());
        let negated: Vec<f64> = curve.iter().map(|v| -v).collect();
        assert_eq!(found(curve, &t, Peak), expected, "{curve:?}");
        assert_eq!(found(&negated, &t, Valley), expected, "{curve:?}");
        assert_eq!(times(curve, &t), expected, "detect_peaks {curve:?}");
    }
}

#[test]
fn the_middle_of_a_flat_top_is_in_time_and_has_the_full_height() {
    let t = [0.0, 1.0, 2.0, 3.0, 7.0, 8.0];
    let curve = [0.0, 1.0, 5.0, 5.0, 5.0, 2.0];
    let peaks: Vec<Landmark> = detect_landmarks(&curve, &t, Peak, 3.0);
    assert_eq!(peaks.len(), 1);
    assert_eq!(
        (peaks[0].position, peaks[0].value, peaks[0].prominence),
        (4.5, 5.0, 3.0)
    );
    let peaks = seasonal(&curve, &t, Some(0.6));
    assert_eq!(peaks.len(), 1);
    assert_eq!(
        (peaks[0].time, peaks[0].value, peaks[0].prominence),
        (4.5, 5.0, 0.6)
    );
}

#[test]
fn peaks_agree_with_the_definition() {
    let mut rng = StdRng::seed_from_u64(144);
    for run in 0..2000 {
        let m = rng.gen_range(4..40);
        let curve = random_steps(&mut rng, m);
        let t = integers(m);
        let expected: Vec<f64> = tops_by_definition(&curve)
            .iter()
            .map(|&(a, b)| 0.5 * (a + b) as f64)
            .collect();
        assert_eq!(found(&curve, &t, Peak), expected, "run {run}: {curve:?}");
    }
}

#[test]
fn a_flat_top_with_rounding_errors_is_one_prominent_peak() {
    let up = f64::EPSILON;
    let curve = [0.0, 0.5, 1.0 + up, 1.0, 1.0 + up, 0.5, 0.0];
    let t = integers(7);
    let one: Vec<f64> = detect_landmarks(&curve, &t, Peak, 0.1)
        .iter()
        .map(|l| l.position)
        .collect();
    assert_eq!(one, [3.0]);
    // Every sample counts without a smallest prominence, as before.
    assert_eq!(found(&curve, &t, Peak), [2.0, 4.0]);
    // Real dips are not rounding errors.
    let dip = [0.0, 0.5, 1.0, 0.99, 1.0, 0.5, 0.0];
    assert!(detect_landmarks(&dip, &t, Peak, 0.1).is_empty());
    // Also with lower peaks between the highest ones.
    let mut rng = StdRng::seed_from_u64(146);
    for run in 0..500 {
        let mut curve = vec![0.0; 40];
        for value in &mut curve[10..=29] {
            *value = 1.0 + up * f64::from(rng.gen_range(0..3));
        }
        curve[10] = 1.0;
        curve[29] = 1.0;
        let peaks = detect_landmarks(&curve, &integers(40), Peak, 0.5);
        assert_eq!(peaks.len(), 1, "run {run}: {curve:?}");
        let tops = tops_by_definition(&curve);
        let highest: Vec<_> = tops
            .iter()
            .filter(|top| curve[top.0] == peaks[0].value)
            .collect();
        let expected = match highest[..] {
            [(first, last)] => 0.5 * (first + last) as f64,
            _ => 19.5,
        };
        assert_eq!(peaks[0].position, expected, "run {run}: {curve:?}");
    }
    // The rules for the ends and for parts that rise further hold as well.
    for no_peak in [
        [1.0, 1.0 - up, 1.0, 0.5, 0.4, 0.3, 0.0],
        [0.0, 0.5, 1.0, 1.0 - up, 1.0, 2.0, 3.0],
    ] {
        assert!(detect_landmarks(&no_peak, &t, Peak, 0.1).is_empty());
    }
}

#[test]
fn the_period_of_an_autocorrelation_with_a_flat_top() {
    // The autocorrelation has equal values at lags 7 and 8, so that the first peak found was the one at 15.
    let y: Vec<f64> = (0..60)
        .map(|i| (2.0 * PI * f64::from(i) / 7.5).sin().round())
        .collect();
    let t = integers(60);
    let plain = estimate_period_acf(&y, 1, 60, &t, 30).period;
    assert!((plain - 7.5).abs() <= 0.5, "{plain}");
    let refined = estimate_period_acf_refined(&y, 1, 60, &t, 30)
        .unwrap()
        .period;
    assert!((refined - 7.5).abs() < 0.02, "{refined}");
}

#[test]
fn a_line_has_no_inflection_in_any_unit() {
    for m in [21, 101, 501] {
        for (start, length) in [(0.0, 1.0), (10.0, 4.0), (1.7e9, 86400.0), (-1.0, 2.0)] {
            for (a, b) in [
                (0.3, 0.1),
                (1.0, 0.0),
                (-7.3, 1e6),
                (2e-9, 1e-7),
                (3e120, 1e121),
            ] {
                let t: Vec<f64> = even(m).iter().map(|u| start + length * u).collect();
                let line: Vec<f64> = even(m).iter().map(|u| a * u + b).collect();
                let places = found(&line, &t, Inflection);
                assert!(places.is_empty(), "m {m}, t from {start}, {a} t + {b}");
            }
        }
    }
}

/// Inflections of integers on an even grid from their exact second differences.
fn inflections_by_definition(y: &[i64]) -> Vec<f64> {
    let bend: Vec<(f64, i64)> = (1..y.len() - 1)
        .map(|i| (i as f64, y[i + 1] - 2 * y[i] + y[i - 1]))
        .filter(|&(_, d)| d != 0)
        .collect();
    let mut places = Vec::new();
    for pair in bend.windows(2) {
        let ((s, d), (t, e)) = (pair[0], pair[1]);
        if (d > 0) != (e > 0) {
            let share = if t - s == 1.0 {
                d.abs() as f64 / (d.abs() + e.abs()) as f64
            } else {
                0.5
            };
            places.push((s + share * (t - s)) / (y.len() - 1) as f64);
        }
    }
    places
}

#[test]
fn inflections_of_straight_pieces_agree_with_exact_arithmetic() {
    let mut rng = StdRng::seed_from_u64(145);
    for run in 0..500 {
        let m = rng.gen_range(6..200);
        let (mut value, mut slope) = (0, 0);
        let y: Vec<i64> = (0..m)
            .map(|_| {
                if rng.gen_bool(0.3) {
                    slope = rng.gen_range(-2..3);
                }
                value += slope;
                value
            })
            .collect();
        let curve: Vec<f64> = y.iter().map(|&v| v as f64).collect();
        let places = found(&curve, &even(m), Inflection);
        let expected = inflections_by_definition(&y);
        assert_eq!(places.len(), expected.len(), "run {run}");
        for (a, b) in places.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-9, "run {run}: {a} instead of {b}");
        }
    }
}

#[test]
fn inflections_of_smooth_curves_stay() {
    // sin(6πt + 1) + offset has its inflections where the sine is 0, also in other units.
    for m in [50, 200, 2000] {
        for (offset, scale) in [(0.0, 1.0), (1e5, 1.0), (0.0, 1e-140), (0.0, 1e140)] {
            for start in [0.0, 100.0] {
                let u = even(m);
                let t: Vec<f64> = u.iter().map(|u| start + u).collect();
                let curve: Vec<f64> = u
                    .iter()
                    .map(|u| scale * (offset + (6.0 * PI * u + 1.0).sin()))
                    .collect();
                let places = found(&curve, &t, Inflection);
                assert_eq!(places.len(), 6, "m {m}, offset {offset}, scale {scale}");
                for (k, place) in places.iter().enumerate() {
                    let truth = start + ((k + 1) as f64 * PI - 1.0) / (6.0 * PI);
                    assert!((place - truth).abs() < 0.1 / m as f64, "{place} {truth}");
                }
            }
        }
    }
}

#[test]
fn the_size_of_psi_does_not_change_the_warp() {
    let t = even(12);
    let psi: Vec<f64> = t.iter().map(|t| 1.0 + 0.5 * (5.0 * t).sin()).collect();
    let warp = psi_to_gam(&psi, &t);
    assert_eq!(warp[11], 1.0);
    for size in [1e-300, 1e-160, 1e-7, 1e-6, 1e-3, 1e100, 1e160, 1e300] {
        let scaled: Vec<f64> = psi.iter().map(|p| size * p).collect();
        for gam in [
            psi_to_gam(&scaled, &t),
            try_psi_to_gam(&scaled, &t).unwrap(),
        ] {
            for (a, b) in gam.iter().zip(&warp) {
                assert!((a - b).abs() < 1e-14, "size {size}: {a} {b}");
            }
        }
    }
    let mut with_nan = psi.clone();
    with_nan[3] = f64::NAN;
    let mut with_infinity = psi;
    with_infinity[3] = f64::INFINITY;
    for unusable in [vec![0.0; 12], with_nan, with_infinity] {
        assert!(psi_to_gam(&unusable, &t).iter().all(|g| g.is_nan()));
        assert!(try_psi_to_gam(&unusable, &t).is_err());
    }
}

#[test]
fn detect_peaks_returns_the_highest_grid_point() {
    let m = 61;
    let t = even(m);
    for k in 0..200 {
        let centre = 0.3 + 0.4 * (f64::from(k) + 0.5) / 200.0;
        let curve: Vec<f64> = t
            .iter()
            .map(|t| (-(t - centre).powi(2) / 0.02).exp())
            .collect();
        let peaks = seasonal(&curve, &t, Some(0.5));
        assert_eq!(peaks.len(), 1, "centre {centre}");
        // A bump that is symmetric has its highest value at the nearest point.
        let steps = (peaks[0].time - centre).abs() * 60.0;
        assert!(steps < 0.5 + 1e-9, "centre {centre}");
        assert!(peaks[0].prominence > 0.9);
    }
}

fn is_invalid<T>(result: Result<T, FdarError>, name: &str) {
    match result {
        Err(FdarError::InvalidParameter { parameter, .. }) => assert_eq!(parameter, name),
        Err(other) => panic!("{name}: {other:?}"),
        Ok(_) => panic!("{name}: accepted"),
    }
}

#[test]
fn a_smoothing_parameter_must_be_finite() {
    let (n, m) = (12, 36);
    let y = FdMatrix::from_column_major(
        (0..n * m)
            .map(|i| (0.37 * (i * i % 97) as f64).sin())
            .collect(),
        n,
        m,
    )
    .unwrap();
    let z = FdMatrix::from_column_major((0..n).map(|i| (i * 7 % 12) as f64).collect(), n, 1);
    let z = z.unwrap();
    let grid = Grid2d::new(even(6), even(6));
    let t = even(m);
    let response: Vec<f64> = (0..n).map(|i| (i as f64).cos()).collect();
    let select = |lambda: f64, penalty: VarSelectPenalty| {
        let mut config = VarSelectConfig::default();
        config.lambda = lambda;
        config.penalty = penalty;
        config.ncomp = 2;
        variable_selection(&[&y], &response, &[&t], None, &config)
    };
    for lambda in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        is_invalid(fosr(&y, &z, lambda), "lambda");
        is_invalid(fosr_2d(&y, &z, &grid, lambda, 0.1), "lambda_s");
        is_invalid(fosr_2d(&y, &z, &grid, 0.1, lambda), "lambda_t");
        is_invalid(
            select(lambda, VarSelectPenalty::GroupLasso),
            "config.lambda",
        );
        // Least squares do not use it.
        assert!(select(lambda, VarSelectPenalty::Ls).is_ok());
    }
    // Negative values still select by GCV.
    assert!(fosr(&y, &z, -1.0).unwrap().lambda >= 0.0);
    assert!(fosr_2d(&y, &z, &grid, -1.0, 0.1).unwrap().lambda_s >= 0.0);
}
