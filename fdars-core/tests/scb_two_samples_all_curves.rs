//! Two-sample confidence bands use all curves of both samples (GH #175).

use fdars_core::inference::scb_two_sample_band;
use fdars_core::tolerance::MultiplierDistribution::Gaussian;
use fdars_core::FdMatrix;

fn sample(n: usize, m: usize, sd: f64) -> FdMatrix {
    let mut x = FdMatrix::zeros(n, m);
    for i in 0..n {
        for j in 0..m {
            x[(i, j)] = sd * (((i * 37 + j * 11) % 97) as f64 / 48.0 - 1.0);
        }
    }
    x
}

#[test]
fn half_width_has_the_standard_error_of_both_samples() {
    let m = 25;
    let t: Vec<f64> = (0..m).map(|j| j as f64 / (m - 1) as f64).collect();
    let (a, b) = (sample(20, m, 1.0), sample(150, m, 2.0));
    let band = scb_two_sample_band(&a, &b, &t, 0.05, 200, 0.95, Gaussian).unwrap();
    // The bandwidth is about one step, so the centers are nearly the means.
    let var = |x: &FdMatrix, j: usize| {
        let c = x.column(j);
        let n = c.len() as f64;
        let mean = c.iter().sum::<f64>() / n;
        c.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0) / n
    };
    for j in 0..m {
        let se = (var(&a, j) + var(&b, j)).sqrt();
        let ratio = band.half_width[j] / (band.critical_value * se);
        assert!((ratio - 1.0).abs() < 0.02, "{j}: {ratio}");
    }
}

#[test]
fn order_of_the_larger_sample_does_not_matter() {
    let m = 25;
    let t: Vec<f64> = (0..m).map(|j| j as f64 / (m - 1) as f64).collect();
    let (a, b) = (sample(20, m, 1.0), sample(150, m, 2.0));
    let mut reversed = FdMatrix::zeros(150, m);
    for i in 0..150 {
        for j in 0..m {
            reversed[(i, j)] = b[(149 - i, j)];
        }
    }
    let r1 = scb_two_sample_band(&a, &b, &t, 0.05, 2000, 0.95, Gaussian).unwrap();
    let r2 = scb_two_sample_band(&a, &reversed, &t, 0.05, 2000, 0.95, Gaussian).unwrap();
    for j in 0..m {
        assert!((r1.estimate[j] - r2.estimate[j]).abs() < 1e-9);
        assert!((r1.half_width[j] / r2.half_width[j] - 1.0).abs() < 0.08);
    }
}

/// Constant curves with the values 0, 1, 2 (variance 1) and 10, 10, 10, 50 (variance 400): the means are 1 and 20.
#[test]
fn band_of_constant_curves_by_hand() {
    let t = [0.0, 0.25, 0.5, 0.75, 1.0];
    let levels =
        |v: &[f64]| FdMatrix::from_column_major(v.repeat(t.len()), v.len(), t.len()).unwrap();
    let (a, b) = (levels(&[0.0, 1.0, 2.0]), levels(&[10.0, 10.0, 10.0, 50.0]));
    for (x, y, sign) in [(&a, &b, -1.0), (&b, &a, 1.0)] {
        let band = scb_two_sample_band(x, y, &t, 0.3, 200, 0.95, Gaussian).unwrap();
        let se = (1.0_f64 / 3.0 + 400.0 / 4.0).sqrt();
        for j in 0..t.len() {
            assert!((band.estimate[j] - sign * 19.0).abs() < 1e-9);
            assert!((band.half_width[j] - band.critical_value * se).abs() < 1e-8);
        }
    }
}

#[test]
fn arguments_are_checked_for_samples_of_different_size() {
    let t: Vec<f64> = (0..9).map(|j| j as f64 / 8.0).collect();
    let (a, b) = (sample(8, 9, 1.0), sample(20, 9, 1.0));
    let run = |a: &FdMatrix, b: &FdMatrix, bw: f64, nb: usize, conf: f64| {
        scb_two_sample_band(a, b, &t, bw, nb, conf, Gaussian)
    };
    assert!(run(&a, &b, 0.2, 50, 0.95).is_ok());
    let few = sample(2, 9, 1.0);
    assert!(run(&few, &b, 0.2, 50, 0.95).is_err());
    assert!(run(&a, &few, 0.2, 50, 0.95).is_err());
    assert!(run(&a, &b, 0.0, 50, 0.95).is_err());
    assert!(run(&a, &b, 0.2, 0, 0.95).is_err());
    assert!(run(&a, &b, 0.2, 50, 1.0).is_err());
}
