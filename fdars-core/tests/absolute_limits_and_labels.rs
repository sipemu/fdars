//! Limits that did not follow the units of the curves, large cluster labels, closed curves with a repeated end
//! point and NaN in `Shapelet::from_source` (GH #175).

use fdars_core::alignment::{
    elastic_align_pair_closed, elastic_align_pair_closed_with_options,
    karcher_mean_closed_with_options, ClosedAlignConfig, ClosedEndPoint,
};
use fdars_core::clustering::{
    calinski_harabasz, silhouette_score, silhouette_score_from_distances, try_silhouette_score,
};
use fdars_core::matrix::FdMatrix;
use fdars_core::seasonal::{
    detect_amplitude_modulation, detect_amplitude_modulation_wavelet, seasonal_strength_spectral,
    ModulationType,
};
use fdars_core::shapelet::Shapelet;
use fdars_core::FdarError;
use std::f64::consts::TAU;

/// Constant curves on three points.
fn levels(values: &[f64]) -> FdMatrix {
    FdMatrix::from_column_major(values.repeat(3), values.len(), 3).unwrap()
}

const T3: [f64; 3] = [0.0, 0.5, 1.0];

/// 24.2 is the value of `calinski_harabasz_score` in scikit-learn for the points 0, 1, 5 and 7.
#[test]
fn calinski_harabasz_in_small_and_large_units() {
    for unit in [1e-100, 1e-20, 1e-6, 1.0, 1e6, 1e100] {
        let x = levels(&[0.0, unit, 5.0 * unit, 7.0 * unit]);
        let ch = calinski_harabasz(&x, &T3, &[0, 0, 1, 1]);
        assert!((ch - 24.2).abs() < 1e-9, "{unit}: {ch}");
    }
}

#[test]
fn calinski_harabasz_without_variance_in_the_clusters() {
    for level in [0.0, 0.1, 1.0, 1234.567] {
        for step in [0.0, 1.0] {
            let v = [
                level,
                level,
                level,
                level + step,
                level + step,
                level + step,
            ];
            let ch = calinski_harabasz(&levels(&v), &T3, &[0, 0, 0, 1, 1, 1]);
            assert_eq!(ch, f64::INFINITY, "{level} {step}");
        }
    }
}

/// The scores do not depend on the numbers of the clusters. Large ones made the function run out of memory.
#[test]
fn silhouette_with_large_labels() {
    let x = levels(&[0.0, 1.0, 5.0, 7.0, 20.0]);
    let expected = silhouette_score(&x, &T3, &[0, 0, 1, 1, 2]);
    assert!((expected[0] - 5.0 / 6.0).abs() < 1e-12);
    let d = (0..25).map(|k| {
        let v = [0.0_f64, 1.0, 5.0, 7.0, 20.0];
        (v[k % 5] - v[k / 5]).abs()
    });
    let d = FdMatrix::from_column_major(d.collect(), 5, 5).unwrap();
    let from_distances = silhouette_score_from_distances(&d, &[0, 0, 1, 1, 2]);
    for big in [1usize << 40, usize::MAX - 1] {
        let labels = [3, 3, big - 1, big - 1, big];
        assert_eq!(silhouette_score(&x, &T3, &labels), expected);
        assert_eq!(silhouette_score_from_distances(&d, &labels), from_distances);
    }
    // This value still marks a curve without a cluster.
    assert!(try_silhouette_score(&x, &T3, &[0, 0, 1, 1, usize::MAX]).is_err());
}

fn growing_sine(unit: f64) -> (Vec<f64>, FdMatrix) {
    let t: Vec<f64> = (0..160).map(|j| j as f64 / 8.0).collect();
    let x = t
        .iter()
        .map(|t| unit * (3.0 + (0.2 + t / 20.0) * (TAU * t / 2.5).sin()))
        .collect();
    (t, FdMatrix::from_column_major(x, 1, 160).unwrap())
}

/// Powers of 2 as units, so that every operation is the same apart from the exponent.
#[test]
fn seasons_and_their_modulation_in_small_units() {
    let (t, x) = growing_sine(1.0);
    let strength = seasonal_strength_spectral(&x, &t, 2.5);
    let envelope = detect_amplitude_modulation(&x, &t, 2.5, 0.15, 0.3);
    let wavelet = detect_amplitude_modulation_wavelet(&x, &t, 2.5, 0.15, 0.3);
    assert!(strength > 0.5);
    assert_eq!(envelope.modulation_type, ModulationType::Emerging);
    for k in [-400, -100, -40, -20, 20, 100] {
        let (t, x) = growing_sine(2.0_f64.powi(k));
        assert!((seasonal_strength_spectral(&x, &t, 2.5) - strength).abs() < 1e-9);
        let r = detect_amplitude_modulation(&x, &t, 2.5, 0.15, 0.3);
        assert_eq!(r.modulation_type, envelope.modulation_type, "2^{k}");
        assert!((r.modulation_score - envelope.modulation_score).abs() < 1e-9);
        assert!((r.amplitude_trend - envelope.amplitude_trend).abs() < 1e-9);
        let r = detect_amplitude_modulation_wavelet(&x, &t, 2.5, 0.15, 0.3);
        assert_eq!(r.modulation_type, wavelet.modulation_type, "2^{k}");
        assert!((r.modulation_score - wavelet.modulation_score).abs() < 1e-9);
    }
}

#[test]
fn constant_curves_have_no_season() {
    let t: Vec<f64> = (0..101).map(|j| j as f64 / 8.0).collect();
    for level in [0.0, 1e-300, 1e-30, 1e-9, 0.1, 1.0, 1234.567] {
        let x = FdMatrix::from_column_major(vec![level; 101], 1, 101).unwrap();
        assert_eq!(seasonal_strength_spectral(&x, &t, 2.5), 0.0, "{level}");
        // With the threshold 0 the envelope of the rounding errors is analyzed.
        let r = detect_amplitude_modulation(&x, &t, 2.5, 0.15, 0.0);
        assert_eq!(
            (r.modulation_score, r.amplitude_trend),
            (0.0, 0.0),
            "{level}"
        );
        let r = detect_amplitude_modulation_wavelet(&x, &t, 2.5, 0.15, 0.0);
        assert_eq!(
            (r.modulation_score, r.amplitude_trend),
            (0.0, 0.0),
            "{level}"
        );
    }
}

fn wave(t: f64) -> f64 {
    (TAU * t).sin() + 0.4 * (2.0 * TAU * t).cos()
}

/// `m` points on [0, 1] with the first one repeated at the end, starting `shift` of the `m - 1` steps later.
fn repeated(m: usize, shift: usize) -> (Vec<f64>, Vec<f64>) {
    let p = m - 1;
    let t = (0..m).map(|j| j as f64 / p as f64).collect();
    let f = (0..m)
        .map(|j| wave(((j + shift) % p) as f64 / p as f64))
        .collect();
    (t, f)
}

fn detect() -> ClosedAlignConfig {
    let mut options = ClosedAlignConfig::default();
    options.end_point = ClosedEndPoint::Detect;
    options
}

/// The rotation doubled the repeated point inside the curve. The distance was 0.049 for a sine with 81 points.
#[test]
fn closed_curves_may_repeat_the_first_point_at_the_end() {
    let (t, f1) = repeated(81, 0);
    for shift in [5, 20, 60, 79] {
        let (_, f2) = repeated(81, shift);
        let r = elastic_align_pair_closed_with_options(&f1, &f2, &t, &detect()).unwrap();
        assert!(r.distance < 1e-9, "{shift}: {}", r.distance);
        assert_eq!((r.optimal_rotation, r.rotation_period), (80 - shift, 80));
        for (a, b) in r.f_aligned.iter().zip(&f1) {
            assert!((a - b).abs() < 1e-9);
        }
        // The curve that was warped, as the documentation of the field describes it.
        let start = f2[r.optimal_rotation % r.rotation_period];
        assert!((r.f_aligned[0] - start).abs() < 1e-9);
    }
}

#[test]
fn closed_curves_without_a_repeated_point_are_rotated_as_before() {
    let t: Vec<f64> = (0..80).map(|j| j as f64 / 80.0).collect();
    let f1: Vec<f64> = t.iter().map(|&t| wave(t)).collect();
    let f2: Vec<f64> = (0..80).map(|j| f1[(j + 20) % 80]).collect();
    let r = elastic_align_pair_closed_with_options(&f1, &f2, &t, &detect()).unwrap();
    assert_eq!(r, elastic_align_pair_closed(&f1, &f2, &t, 0.0).unwrap());
    assert_eq!((r.optimal_rotation, r.rotation_period), (60, 80));
    assert!(r.distance < 1e-9);
    // First and last value are the same, but both are points of their own: the curve is symmetric around 1/2.
    let f1: Vec<f64> = (0..80)
        .map(|j| (TAU * (j as f64 + 0.5) / 80.0).cos())
        .collect();
    let f2: Vec<f64> = (0..80).map(|j| f1[(j + 40) % 80]).collect();
    assert!((f2[0] - f2[79]).abs() < 1e-12);
    let r = elastic_align_pair_closed_with_options(&f1, &f2, &t, &detect()).unwrap();
    assert_eq!((r.optimal_rotation, r.rotation_period), (40, 80));
    assert!(r.distance < 1e-9);
}

/// A start between two points, with the refinement of the rotation.
#[test]
fn refined_rotation_of_a_curve_with_a_repeated_point() {
    let t: Vec<f64> = (0..41).map(|j| j as f64 / 40.0).collect();
    let f1: Vec<f64> = t.iter().map(|&t| wave(t)).collect();
    let f2: Vec<f64> = (0..41).map(|j| wave((j as f64 - 5.37) / 40.0)).collect();
    let mut options = detect();
    options.seed_refine = true;
    let r = elastic_align_pair_closed_with_options(&f1, &f2, &t, &options).unwrap();
    assert_eq!(r.rotation_period, 40);
    assert!((r.optimal_rotation as f64 + r.rotation_offset - 5.37).abs() < 0.02);
    assert!(r.distance < 5e-3, "{}", r.distance);
}

#[test]
fn closed_mean_of_curves_with_a_repeated_point() {
    let curves: Vec<Vec<f64>> = [0, 10, 25].iter().map(|&s| repeated(41, s).1).collect();
    let mut x = FdMatrix::zeros(3, 41);
    for (i, f) in curves.iter().enumerate() {
        for (j, v) in f.iter().enumerate() {
            x[(i, j)] = *v;
        }
    }
    let r = karcher_mean_closed_with_options(&x, &repeated(41, 0).0, 5, 1e-6, &detect()).unwrap();
    assert_eq!(r.rotations, [0, 30, 15]);
    assert_eq!(r.rotation_periods, [41, 40, 40]);
    // All three are the same closed curve.
    for i in 0..3 {
        for (j, v) in curves[0].iter().enumerate() {
            assert!((r.aligned_data[(i, j)] - v).abs() < 1e-6, "{i} {j}");
        }
    }
}

#[test]
fn shapelet_from_values_that_are_not_finite() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let series = [0.0, 1.0, bad, 3.0, 5.0, 4.0];
        let r = Shapelet::from_source(&series, 0, 1, 3);
        assert!(
            matches!(r, Err(FdarError::InvalidParameter { .. })),
            "{r:?}"
        );
        // Values outside the window do not matter.
        let r = Shapelet::from_source(&series, 0, 3, 3).unwrap();
        assert!(r.values.iter().all(|v| v.is_finite()));
    }
}
