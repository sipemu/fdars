//! Quality scores and local differences in small units (GH #175).

use fdars_core::alignment::{
    alignment_quality, elastic_local_difference_test, karcher_mean, pairwise_correlation_score,
    LocalDifferenceConfig, LocalTestMethod,
};
use fdars_core::matrix::FdMatrix;

const UNITS: [f64; 4] = [1e-9, 1e-13, 1.0 / (1_u128 << 100) as f64, 1e-60];

fn grid(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1) as f64).collect()
}

fn matrix(n: usize, t: &[f64], f: impl Fn(usize, f64) -> f64) -> FdMatrix {
    let values = t.iter().flat_map(|&t| (0..n).map(move |i| (i, t)));
    let values = values.map(|(i, t)| f(i, t)).collect();
    FdMatrix::from_column_major(values, n, t.len()).unwrap()
}

fn scaled(x: &FdMatrix, unit: f64) -> FdMatrix {
    let values = x.as_slice().iter().map(|v| v * unit).collect();
    FdMatrix::from_column_major(values, x.nrows(), x.ncols()).unwrap()
}

/// The variance ratios do not have a unit.
#[test]
fn variance_ratios_do_not_depend_on_the_unit() {
    let t = grid(41);
    let x = matrix(5, &t, |i, t| {
        (-((t - 0.4 - 0.05 * i as f64) / 0.15).powi(2)).exp() + 0.1 * (i as f64 * t).cos()
    });
    let mut karcher = karcher_mean(&x, &t, 3, 1e-3, 0.0);
    let aligned = karcher.aligned_data.clone();
    let expected = alignment_quality(&x, &karcher, &t);
    assert!(expected.phase_fraction() > 0.3);
    for unit in UNITS {
        karcher.aligned_data = scaled(&aligned, unit);
        let q = alignment_quality(&scaled(&x, unit), &karcher, &t);
        assert!(
            (q.phase_fraction() - expected.phase_fraction()).abs() < 1e-9,
            "{unit}"
        );
        assert!((q.mean_variance_reduction - expected.mean_variance_reduction).abs() < 1e-9);
        let ratios = q.pointwise_variance_ratio.iter();
        for (a, b) in ratios.zip(&expected.pointwise_variance_ratio) {
            assert!((a - b).abs() < 1e-9 * b.max(1.0), "{unit}: {a} {b}");
        }
    }
}

/// Equal curves have no variance, only rounding errors of their mean.
#[test]
fn equal_curves_have_no_phase_variance() {
    let t = grid(21);
    let x = matrix(3, &t, |_, t| 0.1 + t.sin());
    let mut karcher = karcher_mean(&x, &t, 2, 1e-3, 0.0);
    for unit in [1.0, UNITS[0], UNITS[1], UNITS[2], UNITS[3]] {
        karcher.aligned_data = scaled(&x, unit);
        let q = alignment_quality(&scaled(&x, unit), &karcher, &t);
        assert_eq!(q.phase_fraction(), 0.0, "{unit}");
        assert!(q.pointwise_variance_ratio.iter().all(|&r| r == 1.0));
    }
}

/// The correlations of t, 2t + 1 and 1 - t are 1, -1 and -1, and those of a constant curve count as 0.
#[test]
fn correlations_do_not_depend_on_the_unit() {
    let t = grid(21);
    let lines = matrix(3, &t, |i, t| [t, 2.0 * t + 1.0, 1.0 - t][i]);
    let constant = matrix(3, &t, |i, t| [t, 2.0 * t + 1.0, 0.1][i]);
    for unit in [1.0, UNITS[0], UNITS[1], UNITS[2], UNITS[3]] {
        let score = |x: &FdMatrix| pairwise_correlation_score(&scaled(x, unit), &t).unwrap();
        assert!(
            (score(&lines) + 1.0 / 3.0).abs() < 1e-9,
            "{unit}: {}",
            score(&lines)
        );
        assert!(
            (score(&constant) - 1.0 / 3.0).abs() < 1e-9,
            "{unit}: {}",
            score(&constant)
        );
    }
}

/// Group 1 is higher around the middle.
#[test]
fn amplitude_regions_in_small_units() {
    let t = grid(41);
    let x = matrix(16, &t, |i, t| {
        let noise = 0.02 * (((i * 13 + (t * 40.0).round() as usize * 7) % 11) as f64 - 5.0) / 5.0;
        (1.0 + (i % 2) as f64) * (-((t - 0.5) / 0.15).powi(2)).exp() + noise
    });
    let labels: Vec<usize> = (0..16).map(|i| i % 2).collect();
    let mut config = LocalDifferenceConfig::default();
    config.method = LocalTestMethod::Scb;
    config.max_iter = 2;
    config.scb_nb = 100;
    let covers = |unit: f64| {
        let r = elastic_local_difference_test(&scaled(&x, unit), &t, &labels, &config).unwrap();
        let regions = r.amplitude.regions;
        regions.iter().any(|r| r.t_start < 0.5 && r.t_end > 0.5)
    };
    assert!(covers(1.0));
    assert!(covers(1e-9));
    assert!(covers(2e-13));
}

/// Group 1 has its peak later. The time displacements are small if the unit of time is.
#[test]
fn phase_regions_in_small_units_of_time() {
    let t = grid(41);
    let x = matrix(16, &t, |i, t| {
        let center = 0.45 + 0.1 * (i % 2) as f64 + 0.002 * (i as f64 - 8.0);
        (-((t - center) / 0.12).powi(2)).exp()
    });
    let labels: Vec<usize> = (0..16).map(|i| i % 2).collect();
    let mut config = LocalDifferenceConfig::default();
    config.method = LocalTestMethod::Scb;
    config.max_iter = 2;
    config.scb_nb = 100;
    for unit in [1.0, 1e-9, 1e-12] {
        let time: Vec<f64> = t.iter().map(|t| t * unit).collect();
        let r = elastic_local_difference_test(&x, &time, &labels, &config).unwrap();
        let regions = r.phase.regions;
        let found = |r: &fdars_core::regions::DifferenceRegion| {
            r.t_start < 0.5 * unit && r.t_end > 0.5 * unit
        };
        assert!(regions.iter().any(found), "{unit}: {regions:?}");
        // The displacement is 0 at both ends.
        assert!(regions
            .iter()
            .all(|r| r.t_start > 0.0 && r.t_end < time[40]));
    }
}
