//! Long series are searched up to the highest frequency (GH #153).

use fdars_core::seasonal::*;
use std::f64::consts::PI;

fn grid(m: usize, dt: f64) -> Vec<f64> {
    (0..m).map(|i| i as f64 * dt).collect()
}

/// `amplitude * sin(2 pi t / period + phase)`
fn sine(t: &[f64], period: f64, amplitude: f64, phase: f64) -> Vec<f64> {
    t.iter()
        .map(|t| amplitude * (2.0 * PI * t / period + phase).sin())
        .collect()
}

fn sum(parts: &[Vec<f64>]) -> Vec<f64> {
    (0..parts[0].len())
        .map(|j| parts.iter().map(|p| p[j]).sum())
        .collect()
}

/// Uneven times, 6000 values.
fn long_series() -> (Vec<f64>, Vec<f64>) {
    let t: Vec<f64> = (0..6000)
        .map(|i| i as f64 + 0.3 * (1.7 * i as f64).sin())
        .collect();
    let y = t
        .iter()
        .enumerate()
        .map(|(i, t)| {
            (2.0 * PI * t / 2.5).sin()
                + 0.5 * (2.0 * PI * t / 31.7).cos()
                + 0.4 * (0.37 * ((i * i) % 1000) as f64).sin()
        })
        .collect();
    (t, y)
}

#[test]
fn lomb_scargle_searches_a_long_series_up_to_the_nyquist_factor() {
    let t = grid(12000, 1.0);
    let y = sum(&[sine(&t, 2.5, 1.0, 0.0), sine(&t, 50.0, 0.5, 0.0)]);
    let r = lomb_scargle(&t, &y, None, None, None);
    assert!((r.peak_period - 2.5).abs() < 1e-3, "{}", r.peak_period);
    assert!(*r.frequencies.last().unwrap() >= 0.5 - 1e-12);

    // twice the range, on uneven times
    let (t, _) = long_series();
    let y = sine(&t, 1.6, 1.0, 0.0);
    let r = try_lomb_scargle(&t, &y, None, None, Some(2.0)).unwrap();
    assert!((r.peak_period - 1.6).abs() < 1e-3, "{}", r.peak_period);
}

#[test]
fn lomb_scargle_of_a_long_series_equals_scipy() {
    // scipy 1.17.1: lombscargle(t, y - y.mean(), 2 * pi * f) / y.var(ddof=1)
    let expected: &[(usize, f64)] = &[
        (0, 0.0004697853518023562),
        (1, 0.0007388819364269754),
        (753, 534.1904086565223),
        (754, 432.7419613684966),
        (5000, 0.0034209078668758774),
        (9599, 10.061419219838463),
        (9600, 89.26308235451651),
        (10500, 0.031049196229139195),
        (11500, 0.04439468704678516),
        (11993, 0.332758256849601),
    ];
    let (t, y) = long_series();
    let r = lomb_scargle(&t, &y, None, None, None);
    assert_eq!(r.power.len(), 11995);
    for &(k, p) in expected {
        assert!(
            (r.power[k] - p).abs() <= 1e-9 * p.max(1.0),
            "frequency {k}: {} instead of {p}",
            r.power[k]
        );
    }
}

/// The sums of a long grid do not come from the formula for one frequency. Both must agree.
#[test]
fn lomb_scargle_of_a_long_grid_equals_the_direct_sums() {
    let (t, y) = long_series();
    let shifted: Vec<f64> = t.iter().map(|t| t - 2000.0).collect();
    let even = grid(6000, 0.01);
    for (times, factor) in [(&t, None), (&shifted, Some(1.7)), (&even, Some(2.0))] {
        let all = lomb_scargle(times, &y, None, None, factor);
        assert!(all.power.len() > 10000);
        let every: Vec<usize> = (0..all.power.len()).step_by(97).collect();
        let freqs: Vec<f64> = every.iter().map(|&k| all.frequencies[k]).collect();
        let direct = lomb_scargle(times, &y, Some(&freqs), None, None);
        for (&k, p) in every.iter().zip(&direct.power) {
            assert!(
                (all.power[k] - p).abs() < 1e-7 * p.max(1.0),
                "frequency {k}: {} and {p}",
                all.power[k]
            );
        }
    }
}

#[test]
fn lomb_scargle_does_not_cut_a_grid_that_is_too_large() {
    let t = grid(100, 1.0);
    let y = sine(&t, 7.0, 1.0, 0.0);
    let e = try_lomb_scargle(&t, &y, None, Some(1e9), None).unwrap_err();
    assert!(e.to_string().contains("frequencies"), "{e}");
    let r = lomb_scargle(&t, &y, None, Some(1e9), None);
    assert!(r.peak_period.is_nan() && r.power.is_empty());
    // a given grid has no limit and the oversampling is not used
    assert!(try_lomb_scargle(&t, &y, Some(&[0.1, 0.2]), Some(1e9), None).is_ok());
}
