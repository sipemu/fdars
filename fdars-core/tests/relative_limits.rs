//! Limits that did not follow the units of the data, and the largest label (GH #175).

use fdars_core::clustering::{calinski_harabasz_from_distances, silhouette_score};
use fdars_core::explain::fpc_ale;
use fdars_core::frechet::frechet_anova;
use fdars_core::matrix::FdMatrix;
use fdars_core::scalar_on_function::fregre_lm;
use fdars_core::seasonal::{
    seasonal_strength_spectral, seasonal_strength_variance, seasonal_strength_wavelet,
};
use fdars_core::validation::validate_labels;
use std::f64::consts::{PI, TAU};

const UNITS: [f64; 6] = [1e-140, 1e-30, 1e-11, 1e-8, 1.0, 1e100];

/// 5/6 and 50.4 follow by hand from the points 0, 1, 5 and 7.
#[test]
fn cluster_scores_in_small_units() {
    let x = [0.0, 1.0, 5.0, 7.0];
    for unit in UNITS {
        let curves: Vec<f64> = x.map(|v| v * unit).repeat(3);
        let curves = FdMatrix::from_column_major(curves, 4, 3).unwrap();
        let s = silhouette_score(&curves, &[0.0, 0.5, 1.0], &[0, 0, 1, 1]);
        assert!((s[0] - 5.0 / 6.0).abs() < 1e-9, "{unit}: {s:?}");
        let d: Vec<f64> = (0..16)
            .map(|k| unit * (x[k % 4] - x[k / 4]).abs())
            .collect();
        let d = FdMatrix::from_column_major(d, 4, 4).unwrap();
        let ch = calinski_harabasz_from_distances(&d, &[0, 0, 1, 1]);
        assert!((ch - 50.4).abs() < 1e-9, "{unit}: {ch}");
    }
}

/// Distances of rounding errors do not separate clusters in small units.
#[test]
fn cluster_scores_of_equal_points() {
    for unit in &UNITS[..5] {
        let mut d = FdMatrix::zeros(4, 4);
        for i in 0..4 {
            for j in 0..4 {
                let apart = if (i < 3) != (j < 3) { 1.0 } else { 1e-17 };
                d[(i, j)] = if i == j { 0.0 } else { unit * apart };
            }
        }
        // 0 and 1 in one cluster, 2 in the other one, all at the same place.
        let s = fdars_core::clustering::silhouette_score_from_distances(&d, &[0, 0, 1, 2]);
        assert_eq!(s, [0.0, 0.0, 0.0, 1.0], "{unit}");
    }
}

/// A sine of period 2 over whole periods has only seasonal variance; the strength of a mixture does not depend on the unit.
#[test]
fn seasonal_strength_in_small_units() {
    let m = 100;
    let t: Vec<f64> = (0..m).map(|j| j as f64 * 0.1).collect();
    for unit in UNITS {
        let y: Vec<f64> = t.iter().map(|t| unit * (PI * t).sin()).collect();
        let y = FdMatrix::from_column_major(y, 1, m).unwrap();
        let v = seasonal_strength_variance(&y, &t, 2.0, 1);
        assert!((v - 1.0).abs() < 1e-9, "{unit}: {v}");
        let w = seasonal_strength_wavelet(&y, &t, 2.0);
        assert!(w > 0.95, "{unit}: {w}");
    }
}

#[test]
fn seasonal_strength_of_constant_curves_is_zero() {
    let m = 100;
    let t: Vec<f64> = (0..m).map(|j| j as f64 * 0.1).collect();
    for unit in UNITS {
        for level in [0.0, 0.1, 1234.567, 1e10 / 3.0] {
            // Three curves, so that the mean has rounding errors.
            let y = FdMatrix::from_column_major(vec![unit * level; 3 * m], 3, m).unwrap();
            assert_eq!(
                seasonal_strength_spectral(&y, &t, 2.0),
                0.0,
                "{unit} {level}"
            );
            assert_eq!(
                seasonal_strength_variance(&y, &t, 2.0, 1),
                0.0,
                "{unit} {level}"
            );
            assert_eq!(
                seasonal_strength_wavelet(&y, &t, 2.0),
                0.0,
                "{unit} {level}"
            );
        }
    }
}

/// The effect of a linear model does not depend on the unit of the curves.
#[test]
fn ale_bins_in_small_units() {
    let (n, m) = (40, 30);
    let ale = |unit: f64| {
        let mut x = FdMatrix::zeros(n, m);
        let mut y = vec![0.0; n];
        for i in 0..n {
            let a = ((i * 7) % n) as f64 / n as f64 - 0.5;
            let b = ((i * 13) % n) as f64 / n as f64 - 0.5;
            y[i] = 2.0 * a + b;
            for j in 0..m {
                let u = TAU * j as f64 / (m - 1) as f64;
                x[(i, j)] = unit * (a * u.sin() + 0.5 * b * u.cos());
            }
        }
        let fit = fregre_lm(&x, &y, None, 2).unwrap();
        fpc_ale(&fit, &x, None, 0, 8).unwrap()
    };
    let expected = ale(1.0);
    assert_eq!(expected.ale_values.len(), 8);
    for unit in [1e-30, 1e-15, 1e-14] {
        let r = ale(unit);
        assert_eq!(r.bin_counts, expected.bin_counts, "{unit}");
        for (a, b) in r.ale_values.iter().zip(&expected.ale_values) {
            assert!((a.abs() - b.abs()).abs() < 1e-6, "{unit}: {a} {b}");
        }
    }
}

/// `usize::MAX` classes plus one cannot be counted; this overflowed.
#[test]
fn largest_label_is_an_error() {
    let err = validate_labels(&[0, usize::MAX], 2, 2).unwrap_err();
    assert!(err.to_string().contains("label"), "{err}");
    assert_eq!(validate_labels(&[0, 1 << 40], 2, 2).unwrap(), (1 << 40) + 1);

    let t: Vec<f64> = (0..21).map(|j| j as f64 / 20.0).collect();
    let y = FdMatrix::from_column_major(vec![1.0; 4 * 21], 4, 21).unwrap();
    for label in [usize::MAX, usize::MAX - 1, 1 << 40] {
        let err = frechet_anova(&y, &t, &[0, 0, 1, label], 9, 1).unwrap_err();
        assert!(err.to_string().contains("contiguous"), "{err}");
    }
}
