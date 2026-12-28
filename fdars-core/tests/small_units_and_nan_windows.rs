//! Amplitude modulation for very small units of time, and values that are not finite in `shapelet_distance`.

use fdars_core::matrix::FdMatrix;
use fdars_core::seasonal::{detect_amplitude_modulation_wavelet, ModulationType};
use fdars_core::shapelet::{shapelet_distance, z_normalize_window};

const M: usize = 240;

/// Sine with a growing amplitude, period 1.25, on [0, 15), with the times multiplied by `s`.
fn growing(s: f64) -> (FdMatrix, Vec<f64>) {
    let t: Vec<f64> = (0..M).map(|j| j as f64 / 16.0).collect();
    let x = t
        .iter()
        .map(|&t| (0.2 + t / 15.0) * (2.0 * std::f64::consts::PI * t / 1.25).sin())
        .collect();
    let times = t.iter().map(|t| s * t).collect();
    (FdMatrix::from_column_major(x, 1, M).unwrap(), times)
}

/// The score was 0 if the wavelet amplitude, which has the unit of the root of time, was below 1e-10.
#[test]
fn wavelet_modulation_for_small_units_of_time() {
    let (x, t) = growing(1.0);
    let unit = detect_amplitude_modulation_wavelet(&x, &t, 1.25, 0.15, 0.3);
    assert_eq!(unit.modulation_type, ModulationType::Emerging);
    for k in [-200, -100, -60, 100, 200] {
        let s = 2.0_f64.powi(k);
        let (x, t) = growing(s);
        let r = detect_amplitude_modulation_wavelet(&x, &t, 1.25 * s, 0.15, 0.3);
        assert_eq!(r.modulation_type, unit.modulation_type, "2^{k}");
        assert!((r.modulation_score - unit.modulation_score).abs() < 1e-9);
        assert!((r.amplitude_trend - unit.amplitude_trend).abs() < 1e-9);
    }
}

/// Windows with NaN were skipped, or the distance was NaN if the first one had it.
#[test]
fn shapelet_distance_names_a_value_that_is_not_finite() {
    let shapelet = z_normalize_window(&[1.0, 4.0, 2.0]);
    let series = [0.0, 9.0, 1.0, 4.0, 2.0, 7.0];
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for k in 0..series.len() {
            let mut x = series;
            x[k] = bad;
            let error = shapelet_distance(&shapelet, &x, f64::INFINITY).unwrap_err();
            assert!(error.to_string().contains("series"), "{error}");
        }
        let mut s = shapelet.clone();
        s[1] = bad;
        let error = shapelet_distance(&s, &series, f64::INFINITY).unwrap_err();
        assert!(error.to_string().contains("shapelet_z"), "{error}");
    }
    let (distance, offset) = shapelet_distance(&shapelet, &series, f64::INFINITY).unwrap();
    assert!(distance < 1e-9);
    assert_eq!(offset, 2);
}
