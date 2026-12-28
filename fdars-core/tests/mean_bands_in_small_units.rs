//! Bands for means and equivalence tests in small units (GH #175): the band for curves times a power of 2 is the band
//! for the curves times this power, and the critical value is the same.

use fdars_core::inference::{mean_scb, scb_two_sample_band};
use fdars_core::matrix::FdMatrix;
use fdars_core::tolerance::{
    equivalence_test, equivalence_test_one_sample, scb_mean_degras, EquivalenceBootstrap,
    MultiplierDistribution, ToleranceBand,
};

const M: usize = 21;
const GAUSS: MultiplierDistribution = MultiplierDistribution::Gaussian;

/// Curves whose standard deviation grows from 0.1 to 1.1, times `unit`.
fn curves(n: usize, start: usize, shift: f64, unit: f64) -> FdMatrix {
    let noise = |k: usize| {
        let v = (k as f64 * 12.9898).sin() * 43_758.545_3;
        v - v.floor() - 0.5
    };
    let mut x = FdMatrix::zeros(n, M);
    for i in 0..n {
        for j in 0..M {
            let t = j as f64 / (M - 1) as f64;
            let wave = noise(start + 3 * i) + noise(start + 3 * i + 1) * (6.0 * t).sin();
            x[(i, j)] = unit * (shift + t * t + (0.1 + t) * wave);
        }
    }
    x
}

fn grid() -> Vec<f64> {
    (0..M).map(|j| j as f64 / (M - 1) as f64).collect()
}

fn assert_scaled(band: &ToleranceBand, reference: &ToleranceBand, unit: f64, what: &str) {
    for j in 0..M {
        let ratio = band.half_width[j] / unit / reference.half_width[j];
        assert!((ratio - 1.0).abs() < 1e-6, "{what}, point {j}: {ratio}");
        let shift = band.center[j] / unit - reference.center[j];
        assert!(shift.abs() < 1e-6, "{what}, point {j}: {shift}");
    }
}

const POWERS: [i32; 5] = [-20, -45, -50, -60, -200];

#[test]
fn bands_for_the_mean_follow_the_units() {
    let t = grid();
    let x = |unit: f64| curves(15, 1, 0.0, unit);
    let reference = scb_mean_degras(&x(1.0), &t, 0.2, 200, 0.95, GAUSS).unwrap();
    for power in POWERS {
        let unit = 2f64.powi(power);
        let what = format!("2^{power}");
        let band = scb_mean_degras(&x(unit), &t, 0.2, 200, 0.95, GAUSS).unwrap();
        assert_scaled(&band, &reference, unit, &what);
        assert_eq!(mean_scb(&x(unit), &t, 0.2, 200, 0.95, GAUSS).unwrap(), band);
    }
}

#[test]
fn bands_for_two_samples_follow_the_units() {
    let t = grid();
    for n_b in [15, 24] {
        let run = |unit: f64| {
            let (a, b) = (curves(15, 1, 0.3, unit), curves(n_b, 500, 0.0, unit));
            scb_two_sample_band(&a, &b, &t, 0.2, 200, 0.95, GAUSS).unwrap()
        };
        let reference = run(1.0);
        for power in POWERS {
            let r = run(2f64.powi(power));
            let what = format!("{n_b} curves, 2^{power}");
            assert!(
                (r.critical_value / reference.critical_value - 1.0).abs() < 1e-6,
                "{what}"
            );
            assert!(
                (r.statistic / reference.statistic - 1.0).abs() < 1e-6,
                "{what}"
            );
            assert_eq!(r.rejected, reference.rejected, "{what}");
        }
    }
}

#[test]
fn equivalence_tests_follow_the_units() {
    let bootstrap = EquivalenceBootstrap::Multiplier(GAUSS);
    let one = |unit: f64| {
        let x = curves(15, 1, 0.0, unit);
        equivalence_test_one_sample(&x, &[0.0; M], 1.4 * unit, 0.05, 200, bootstrap, 1).unwrap()
    };
    let two = |unit: f64| {
        let (a, b) = (curves(15, 1, 0.1, unit), curves(24, 500, 0.0, unit));
        equivalence_test(&a, &b, 0.4 * unit, 0.05, 200, bootstrap, 1).unwrap()
    };
    for power in POWERS {
        let unit = 2f64.powi(power);
        for (r, reference, what) in [(one(unit), one(1.0), "one"), (two(unit), two(1.0), "two")] {
            let what = format!("{what}, 2^{power}");
            assert_scaled(&r.scb, &reference.scb, unit, &what);
            assert!((r.p_value - reference.p_value).abs() < 1e-12, "{what}");
            assert_eq!(r.equivalent, reference.equivalent, "{what}");
        }
    }
}

/// Points where all curves have the same value, and equal curves, have a band without width in any units.
#[test]
fn points_without_variance_have_no_width() {
    let bootstrap = EquivalenceBootstrap::Multiplier(GAUSS);
    for power in [0, -20, -60, -200] {
        let unit = 2f64.powi(power);
        let mut x = curves(15, 1, 0.0, unit);
        for i in 0..15 {
            x[(i, 0)] = 0.25 * unit;
        }
        let run = |x: &FdMatrix| {
            equivalence_test_one_sample(x, &[0.0; M], 2.0 * unit, 0.05, 200, bootstrap, 1).unwrap()
        };
        let r = run(&x);
        assert!(
            (0.0..1e-13 * unit).contains(&r.scb.half_width[0]),
            "2^{power}"
        );
        assert!(r.scb.half_width[1] > 0.01 * unit, "2^{power}");
        let r = run(&FdMatrix::from_column_major(vec![unit; 15 * M], 15, M).unwrap());
        assert!(r.scb.half_width.iter().all(|h| (0.0..1e-13).contains(h)));
        assert!(r.equivalent && r.p_value == 0.0, "2^{power}");
    }
}
