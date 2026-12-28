//! Period detectors with less than two cycles and with a linear trend (GH #171).

use fdars_core::seasonal::*;
use std::f64::consts::PI;

fn grid(m: usize) -> Vec<f64> {
    (0..m).map(|i| i as f64).collect()
}

fn series(m: usize, f: impl Fn(f64) -> f64) -> Vec<f64> {
    (0..m).map(|i| f(i as f64)).collect()
}

fn sine(x: f64) -> f64 {
    (2.0 * PI * x).sin()
}

fn acf(y: &[f64]) -> f64 {
    let t = grid(y.len());
    try_estimate_period_acf(y, 1, y.len(), &t, y.len() / 2)
        .unwrap()
        .period
}

fn acf_refined(y: &[f64]) -> f64 {
    let t = grid(y.len());
    estimate_period_acf_refined(y, 1, y.len(), &t, y.len() / 2)
        .unwrap()
        .period
}

fn sazed_period(y: &[f64]) -> f64 {
    try_sazed(y, &grid(y.len()), None).unwrap().period
}

/// With less than two cycles no candidate has an autocorrelation at its period, and all scores are 0. The
/// weakest candidate was returned.
#[test]
fn autoperiod_takes_the_strongest_candidate_if_no_score_is_positive() {
    let m = 100;
    let t = grid(m);
    let mut without_score = 0;
    for cycles in [1.6, 1.7, 1.8, 1.9] {
        for harmonic in [0.0, 0.3, 0.5] {
            let p = m as f64 / cycles;
            let y = series(m, |x| sine(x / p + 0.1) + harmonic * sine(3.0 * x / p));
            let found = try_autoperiod(&y, &t, None, None).unwrap();
            if found.candidates.iter().any(|c| c.combined_score > 0.0) {
                continue;
            }
            without_score += 1;
            // So few cycles do not give the period exactly.
            assert!(
                (found.period / p - 1.0).abs() < 0.2,
                "{cycles} cycles, harmonic {harmonic}: expected {p}, got {}",
                found.period
            );
        }
    }
    assert!(without_score >= 3, "{without_score}");
}

/// The trend lowered the peaks of the autocorrelation until none was left, or moved them.
#[test]
fn periods_with_a_linear_trend() {
    let m = 240;
    for p in [48.0, 60.0, 80.0] {
        for slope in [0.02, -0.03, 0.05] {
            let y = series(m, |x| 5.0 + sine(x / p + 0.2) + slope * x);
            let what = format!("period {p}, slope {slope}");
            for (name, found) in [
                ("acf", acf(&y)),
                ("refined", acf_refined(&y)),
                ("sazed", sazed_period(&y)),
            ] {
                assert!(
                    (found / p - 1.0).abs() < 0.06,
                    "{name}, {what}: got {found}"
                );
            }
        }
    }
}

/// Nothing but rounding is left of a straight line.
#[test]
fn straight_lines_have_no_period() {
    for m in [20, 100, 501] {
        for slope in [0.3, -1e-7, 1e9] {
            let y = series(m, |x| 2.0 + slope * x);
            for found in [acf(&y), acf_refined(&y), sazed_period(&y)] {
                assert!(found.is_nan(), "{m} points, slope {slope}: {found}");
            }
        }
    }
}
