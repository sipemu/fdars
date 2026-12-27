//! Elastic regression and multiresolution alignment do not depend on the unit or the origin of time,
//! and derivatives on uneven grids are second-order accurate (GH #143).
//!
//! References: the same curves on [0, 1], and derivatives in closed form.

use fdars_core::alignment::{elastic_align_pair_multires, MultiresConfig};
use fdars_core::elastic_regression::{
    elastic_regression, scalar_on_shape, IndexMethod, ScalarOnShapeConfig,
};
use fdars_core::fdata::{deriv, Deriv2DResult, DerivDomain, DerivResult};
use fdars_core::matrix::FdMatrix;

const N: usize = 8;

fn even(m: usize, start: f64, length: f64) -> Vec<f64> {
    (0..m)
        .map(|j| start + length * j as f64 / (m - 1) as f64)
        .collect()
}

fn bump(s: f64, centre: f64, width: f64) -> f64 {
    (-((s - centre) / width).powi(2)).exp()
}

fn template(s: f64) -> f64 {
    bump(s, 0.3, 0.12) + 0.6 * bump(s, 0.72, 0.13) + 0.3 * s
}

fn template_slope(s: f64) -> f64 {
    let slope = |c: f64, w: f64| -2.0 * (s - c) / (w * w) * bump(s, c, w);
    slope(0.3, 0.12) + 0.6 * slope(0.72, 0.13) + 0.3
}

fn phase(i: usize) -> f64 {
    (i as f64 + 0.5) / N as f64 - 0.5
}

/// Warped curves with different heights, at `m` even points over any domain.
fn curves(m: usize) -> FdMatrix {
    let mut data = FdMatrix::zeros(N, m);
    for i in 0..N {
        let height = 1.0 + 0.25 * (i as f64 * 2.4).sin();
        for (j, s) in even(m, 0.0, 1.0).into_iter().enumerate() {
            data[(i, j)] = height * template(s + phase(i) * s * (1.0 - s));
        }
    }
    data
}

fn response() -> Vec<f64> {
    (0..N)
        .map(|i| (i as f64 * 2.4).sin() + 1.5 * phase(i) + 0.1 * (i as f64 * 5.1).cos())
        .collect()
}

fn rms(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let sum: f64 = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum();
    (sum / a.len() as f64).sqrt()
}

fn relative_rms(a: &[f64], b: &[f64]) -> f64 {
    rms(a, b) / rms(b, &vec![0.0; b.len()])
}

fn scaled(values: &[f64], factor: f64) -> Vec<f64> {
    values.iter().map(|v| v * factor).collect()
}

/// Start and length: shifted, short and long domains.
const DOMAINS: [(f64, f64); 7] = [
    (10.0, 1.0),
    (10.0, 4.0),
    (-3.0, 0.5),
    (0.0, 1e-4),
    (0.0, 1e-6),
    (0.0, 1e3),
    (1.7e9, 86_400.0),
];

// ─── Regression ─────────────────────────────────────────────────────────────

/// Fitted values on two such grids differed by up to 2.4 on [10, 14] before GH #159.
#[test]
fn elastic_regression_on_a_shifted_domain_does_not_depend_on_the_grid() {
    let y = response();
    let beta_error = |start: f64, length: f64| {
        let fit = |m: usize| {
            let t = even(m, start, length);
            elastic_regression(&curves(m), &y, &t, 4, 0.1, 5, 1e-6).unwrap()
        };
        let (a, b) = (fit(61), fit(91));
        let error = rms(&a.fitted_values, &b.fitted_values);
        assert!(error < 1e-3, "[{start}, +{length}]: fitted {error}");
        // Every 1/30 of the domain is a point of both grids.
        let beta_a: Vec<f64> = a.beta.iter().step_by(2).copied().collect();
        let beta_b: Vec<f64> = b.beta.iter().step_by(3).copied().collect();
        relative_rms(&beta_a, &beta_b)
    };
    let (unit, shifted) = (beta_error(0.0, 1.0), beta_error(10.0, 4.0));
    assert!(shifted < 1.5 * unit, "beta {shifted}, on [0, 1] {unit}");
}

#[test]
fn elastic_regression_does_not_depend_on_the_unit_of_time() {
    let (x, y) = (curves(41), response());
    let fit = |t: &[f64]| elastic_regression(&x, &y, t, 6, 0.0, 4, 1e-6).unwrap();
    let unit = fit(&even(41, 0.0, 1.0));
    for (start, length) in DOMAINS {
        let f = fit(&even(41, start, length));
        // The integral of q * beta has no unit of time, and q has the unit 1 / sqrt(time).
        let beta = scaled(&f.beta, length.sqrt());
        let error = relative_rms(&beta, &unit.beta);
        assert!(error < 1e-6, "[{start}, +{length}]: beta {error}");
        let error = rms(&f.fitted_values, &unit.fitted_values);
        assert!(error < 1e-6, "[{start}, +{length}]: fitted {error}");
    }
}

#[test]
fn scalar_on_shape_does_not_depend_on_the_unit_of_time() {
    let (x, y) = (curves(41), response());
    for index_method in [IndexMethod::Identity, IndexMethod::Polynomial(1)] {
        let mut config = ScalarOnShapeConfig::default();
        config.nbasis = 5;
        config.lambda = 0.0;
        config.max_iter_outer = 2;
        config.max_iter_inner = 3;
        config.index_method = index_method;
        let fit = |t: &[f64]| scalar_on_shape(&x, &y, t, &config).unwrap();
        let unit = fit(&even(41, 0.0, 1.0));
        for (start, length) in DOMAINS {
            let f = fit(&even(41, start, length));
            let error = relative_rms(&scaled(&f.beta, length.sqrt()), &unit.beta);
            assert!(error < 1e-5, "[{start}, +{length}]: beta {error}");
            let error = rms(&f.fitted_values, &unit.fitted_values);
            assert!(error < 1e-5, "[{start}, +{length}]: fitted {error}");
            // g belongs to the integrals of the curves, which are `length` times larger.
            for (k, (a, b)) in f
                .g_coefficients
                .iter()
                .zip(&unit.g_coefficients)
                .enumerate()
            {
                let a = a * length.powi(k as i32 + 1);
                assert!((a - b).abs() < 1e-4 * b.abs().max(1.0), "g {a} {b}");
            }
        }
    }
}

// ─── Multiresolution alignment ──────────────────────────────────────────────

#[test]
fn multiresolution_refinement_does_not_depend_on_the_unit_of_time() {
    let m = 80;
    let x = curves(m);
    let (f1, f2) = (x.row(0), x.row(7));
    let config = MultiresConfig::default();
    let mut coarse = MultiresConfig::default();
    coarse.n_refine_steps = 0;
    let unit_grid = even(m, 0.0, 1.0);
    let unit = elastic_align_pair_multires(&f1, &f2, &unit_grid, &config).unwrap();
    let unrefined = elastic_align_pair_multires(&f1, &f2, &unit_grid, &coarse).unwrap();
    assert!(unit.distance < 0.95 * unrefined.distance);
    for (start, length) in DOMAINS {
        let t = even(m, start, length);
        let r = elastic_align_pair_multires(&f1, &f2, &t, &config).unwrap();
        let gamma: Vec<f64> = r.gamma.iter().map(|g| (g - start) / length).collect();
        assert!(
            r.distance < 0.95 * unrefined.distance,
            "[{start}, +{length}]"
        );
        if start > 1e6 {
            // The refinement accepts or rejects single steps. Seconds since 1970 are rounded to
            // 1e-12 of a day, which is enough to change such decisions.
            continue;
        }
        let error = rms(&gamma, &unit.gamma);
        assert!(error < 1e-9, "[{start}, +{length}]: warp {error}");
        let error = (r.distance / unit.distance - 1.0).abs();
        assert!(error < 1e-9, "[{start}, +{length}]: distance {error}");
    }
}

// ─── Derivatives ────────────────────────────────────────────────────────────

fn deriv_1d(values: Vec<f64>, t: &[f64], nderiv: usize) -> Vec<f64> {
    let data = FdMatrix::from_column_major(values, 1, t.len()).unwrap();
    match deriv(&data, DerivDomain::OneD { argvals: t, nderiv }) {
        DerivResult::OneD(d) => d.row(0),
        _ => unreachable!(),
    }
}

/// Steps in the ratio 7 to 3, on every number of points.
fn alternating(m: usize) -> Vec<f64> {
    let h = 1.0 / (m - 1) as f64;
    even(m, 0.0, 1.0)
        .into_iter()
        .enumerate()
        .map(|(j, s)| if j % 2 == 1 { s + 0.4 * h } else { s })
        .collect()
}

fn max_error(values: &[f64], truth: impl Fn(usize) -> f64) -> f64 {
    let errors = values.iter().enumerate().map(|(j, v)| (v - truth(j)).abs());
    errors.fold(0.0, f64::max)
}

#[test]
fn derivative_of_a_parabola_is_exact_inside() {
    let t = [0.0, 0.1, 0.5, 0.6, 1.4, 1.5, 3.0];
    let d = deriv_1d(t.iter().map(|s| 3.0 * s * s - 2.0 * s).collect(), &t, 1);
    for j in 1..6 {
        assert!((d[j] - (6.0 * t[j] - 2.0)).abs() < 1e-12, "{j}: {}", d[j]);
    }
    // One-sided differences at the ends, as on an even grid.
    assert!((d[0] - (3.0 * 0.1 - 2.0)).abs() < 1e-12);
    assert!((d[6] - (3.0 * 4.5 - 2.0)).abs() < 1e-12);
}

#[test]
fn derivatives_on_uneven_grids_converge_with_the_square_of_the_step() {
    let error = |m: usize| {
        let t = alternating(m);
        let d = deriv_1d(t.iter().map(|&s| template(s)).collect(), &t, 1);
        max_error(&d[1..m - 1], |j| template_slope(t[j + 1]))
    };
    let (coarse, fine) = (error(161), error(321));
    // 0.17 with the old quotient, whose error is only halved.
    assert!(fine < 0.01, "{fine}");
    assert!(coarse / fine > 3.6, "{coarse} {fine}");
}

#[test]
fn even_grids_keep_the_central_quotient_bit_for_bit() {
    for (start, length) in [(0.0, 1.0), (2.0, 7.3), (1.7e9, 86_400.0)] {
        let t = even(23, start, length);
        let y: Vec<f64> = (0..23).map(|j| (j as f64 * 0.7).sin() * 1e3).collect();
        let d = deriv_1d(y.clone(), &t, 1);
        for j in 1..22 {
            let quotient = (y[j + 1] - y[j - 1]) / (t[j + 1] - t[j - 1]);
            assert_eq!(d[j].to_bits(), quotient.to_bits());
        }
    }
}

#[test]
fn a_repeated_point_keeps_the_quotient_over_both_steps() {
    let d = deriv_1d(vec![0.0, 1.0, 2.0, 7.0], &[0.0, 1.0, 1.0, 2.0], 1);
    assert_eq!(d, [1.0, 2.0, 6.0, 5.0]);
}

#[test]
fn partial_derivatives_on_uneven_grids() {
    let s = [0.0, 0.1, 0.5, 0.6, 1.0];
    let t = [0.0, 0.4, 0.5, 1.2];
    let even_t = even(4, 0.0, 1.2);
    let f = |s: f64, t: f64| (1.0 + s - 2.0 * s * s) * (2.0 - t + 3.0 * t * t);
    let run = |s: &[f64], t: &[f64]| -> Deriv2DResult {
        let values = t.iter().flat_map(|&t| s.iter().map(move |&s| f(s, t)));
        let data = FdMatrix::from_column_major(values.collect(), 1, s.len() * t.len()).unwrap();
        let domain = DerivDomain::TwoD {
            argvals_s: s,
            argvals_t: t,
            m1: s.len(),
            m2: t.len(),
        };
        match deriv(&data, domain) {
            DerivResult::TwoD(d) => d,
            _ => unreachable!(),
        }
    };
    for t in [&t[..], &even_t[..]] {
        for (s, t, transposed) in [(&s[..], t, false), (t, &s[..], true)] {
            let d = run(s, t);
            for (b, &v) in t.iter().enumerate().take(t.len() - 1).skip(1) {
                for (a, &u) in s.iter().enumerate().take(s.len() - 1).skip(1) {
                    let g = a + b * s.len();
                    let ds = (1.0 - 4.0 * u) * (2.0 - v + 3.0 * v * v);
                    let dt = (1.0 + u - 2.0 * u * u) * (6.0 * v - 1.0);
                    let dsdt = (1.0 - 4.0 * u) * (6.0 * v - 1.0);
                    assert!((d.ds[(0, g)] - ds).abs() < 1e-12, "ds {transposed}");
                    assert!((d.dt[(0, g)] - dt).abs() < 1e-12, "dt {transposed}");
                    assert!((d.dsdt[(0, g)] - dsdt).abs() < 1e-11, "dsdt {transposed}");
                }
            }
        }
    }
}
