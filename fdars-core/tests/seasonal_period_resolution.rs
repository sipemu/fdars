//! Periods between two FFT frequencies (GH #147).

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

/// Reproducible values without a visible period, about uniform in -1..1.
fn noise(m: usize, scale: f64) -> Vec<f64> {
    let mut state = 12345u64;
    (0..m)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            scale * ((state >> 11) as f64 / (1u64 << 52) as f64 - 1.0)
        })
        .collect()
}

/// Period and amplitude have the expected values.
fn assert_period(d: &DetectedPeriod, period: f64, amplitude: f64, tol: f64) {
    assert!(
        (d.period / period - 1.0).abs() < tol && (d.amplitude / amplitude - 1.0).abs() < tol,
        "expected period {period} and amplitude {amplitude}: {d:?}"
    );
}

#[test]
fn a_period_between_two_fft_frequencies_is_removed_completely() {
    // the example of the issue, 5.5 cycles
    let t = grid(201, 0.05);
    let y = sine(&t, 1.818, 1.0, 0.0);
    for (confidence, strength) in [(0.4, 0.15), (0.0, 0.0)] {
        let d = detect_multiple_periods(&y, 1, 201, &t, 4, confidence, strength);
        assert_eq!(d.len(), 1, "{d:?}");
        assert_period(&d[0], 1.818, 1.0, 1e-6);
        assert!(d[0].strength > 0.95, "{d:?}");
    }
}

#[test]
fn several_periods_between_fft_frequencies_with_a_mean() {
    for m in [120usize, 365, 1000] {
        let t = grid(m, 1.0);
        let l = m as f64;
        let (p1, p2, p3) = (l / 6.45, l / 15.3, l / 27.7);
        let y = sum(&[
            sine(&t, p1, 2.0, 0.3),
            sine(&t, p2, 1.0, 1.0),
            sine(&t, p3, 0.6, 2.0),
            vec![40.0; m],
        ]);
        let d = detect_multiple_periods(&y, 1, m, &t, 6, 0.4, 0.15);
        assert_eq!(d.len(), 3, "{d:?}");
        assert_period(&d[0], p1, 2.0, 1e-6);
        assert_period(&d[1], p2, 1.0, 1e-6);
        assert_period(&d[2], p3, 0.6, 1e-6);
    }
}

#[test]
fn periods_between_fft_frequencies_with_noise() {
    let m = 400;
    let t = grid(m, 1.0);
    let y = sum(&[
        sine(&t, 400.0 / 12.5, 1.0, 0.3),
        sine(&t, 400.0 / 31.6, 0.8, 1.0),
        noise(m, 0.5),
    ]);
    let d = detect_multiple_periods(&y, 1, m, &t, 5, 0.4, 0.15);
    assert_eq!(d.len(), 2, "{d:?}");
    // the standard error of the frequency is about 0.01 cycles
    assert!((400.0 / d[0].period - 12.5).abs() < 0.05, "{d:?}");
    assert!((400.0 / d[1].period - 31.6).abs() < 0.05, "{d:?}");
    assert!((d[0].amplitude - 1.0).abs() < 0.08 && (d[1].amplitude - 0.8).abs() < 0.08);
}

/// A series that covers whole cycles keeps the periods of the FFT exactly, also with a second
/// period, noise or a trend, and for any number of requested periods.
#[test]
fn a_period_on_an_fft_frequency_stays_as_it_is() {
    let m = 200;
    let t = grid(m, 1.0);
    let pure = sine(&t, 20.0, 1.0, 0.4);
    let two = sum(&[pure.clone(), sine(&t, 200.0 / 13.0, 0.7, 1.0)]);
    let trend: Vec<f64> = t.iter().map(|t| 0.002 * t).collect();
    for (what, y) in [
        ("pure", pure.clone()),
        ("two", two.clone()),
        ("noise", sum(&[pure.clone(), noise(m, 0.6)])),
        ("two, noise", sum(&[two, noise(m, 0.6)])),
        ("trend", sum(&[pure, trend])),
    ] {
        for max_periods in [1, 2, 5] {
            let d = detect_multiple_periods(&y, 1, m, &t, max_periods, 0.4, 0.15);
            let fft = 1.0 / (10.0 / 200.0);
            assert_eq!(d[0].period.to_bits(), f64::to_bits(fft), "{what}: {d:?}");
        }
    }
}

/// The shortest period a grid can show has no sine part: the amplitude was twice as large, so that
/// the series came back with the opposite sign and was found again and again.
#[test]
fn an_alternating_series_has_one_period() {
    for m in [50usize, 200] {
        let t = grid(m, 1.0);
        let y: Vec<f64> = (0..m)
            .map(|i| if i % 2 == 0 { 1.5 } else { -1.5 })
            .collect();
        let d = detect_multiple_periods(&y, 1, m, &t, 5, 0.4, 0.15);
        assert_eq!(d.len(), 1, "{d:?}");
        assert_period(&d[0], 2.0, 1.5, 1e-12);
    }
}

/// Without thresholds the rounding errors of a removed sinusoid are not a period.
#[test]
fn rounding_errors_are_not_a_period() {
    let t = grid(200, 1.0);
    let y = sine(&t, 20.0, 1.0, 0.4);
    let d = detect_multiple_periods(&y, 1, 200, &t, 4, 0.0, 0.0);
    assert_eq!(d.len(), 1, "{d:?}");
}
