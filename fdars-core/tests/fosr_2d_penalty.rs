//! The penalties of `fosr_2d` act along the axes they are named after, and a negative value selects
//! them by GCV (GH #173). References: closed forms and dense matrices built here.

use fdars_core::function_on_scalar_2d::{fosr_2d, predict_fosr_2d, Fosr2dResult, Grid2d};
use fdars_core::matrix::FdMatrix;
use nalgebra::{DMatrix, DVector};

const N: usize = 12;

fn grid(m1: usize, m2: usize) -> Grid2d {
    let even = |m: usize| (0..m).map(|j| j as f64 / (m - 1) as f64).collect();
    Grid2d::new(even(m1), even(m2))
}

fn predictors() -> FdMatrix {
    let mut z = FdMatrix::zeros(N, 2);
    for i in 0..N {
        z[(i, 0)] = (i as f64 * 1.7).sin();
        z[(i, 1)] = ((i * 5) % N) as f64 / N as f64;
    }
    z
}

/// Reproducible values that look random, with mean 0 and variance 1.
fn noise(i: usize, a: usize, b: usize) -> f64 {
    let mut h = (i * 1_000_003 + a * 7919 + b * 104_729 + 17) as u64;
    for _ in 0..3 {
        h = (h ^ (h >> 31)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    ((h >> 11) as f64 / (1_u64 << 53) as f64 - 0.5) * 12.0_f64.sqrt()
}

/// Curves `1 + z_1 beta(a, b)` at the points with the indices `a` along s and `b` along t.
fn surfaces(g: &Grid2d, sigma: f64, beta: impl Fn(usize, usize) -> f64) -> FdMatrix {
    let z = predictors();
    let mut y = FdMatrix::zeros(N, g.total());
    for i in 0..N {
        for b in 0..g.m2() {
            for a in 0..g.m1() {
                y[(i, a + b * g.m1())] = 1.0 + z[(i, 0)] * beta(a, b) + sigma * noise(i, a, b);
            }
        }
    }
    y
}

/// Sum of the squared second differences along both axes, as a matrix for points in the order of
/// the data. Built from the definition, one difference at a time.
fn dense_penalty(m1: usize, m2: usize, lambda_s: f64, lambda_t: f64) -> DMatrix<f64> {
    let m = m1 * m2;
    let at = |a: usize, b: usize| a + b * m1;
    let mut p = DMatrix::zeros(m, m);
    let mut add = |points: [usize; 3], lambda: f64| {
        let mut d = DVector::zeros(m);
        for (g, c) in points.into_iter().zip([1.0, -2.0, 1.0]) {
            d[g] = c;
        }
        p += lambda * &d * d.transpose();
    };
    for b in 0..m2 {
        for a in 1..m1 - 1 {
            add([at(a - 1, b), at(a, b), at(a + 1, b)], lambda_s);
        }
    }
    for b in 1..m2 - 1 {
        for a in 0..m1 {
            add([at(a, b - 1), at(a, b), at(a, b + 1)], lambda_t);
        }
    }
    p
}

struct Dense {
    beta: DMatrix<f64>,
    gcv: f64,
}

/// Least squares at every point, then `(I + P)^-1`; GCV with the trace of the whole hat matrix.
fn dense_fit(y: &FdMatrix, g: &Grid2d, lambda_s: f64, lambda_t: f64) -> Dense {
    let z = predictors();
    let x = DMatrix::from_fn(N, 3, |i, j| if j == 0 { 1.0 } else { z[(i, j - 1)] });
    let m = g.total();
    let y = DMatrix::from_fn(N, m, |i, k| y[(i, k)]);
    let ols = (x.transpose() * &x).try_inverse().unwrap() * x.transpose();
    let smoother = (DMatrix::identity(m, m) + dense_penalty(g.m1(), g.m2(), lambda_s, lambda_t))
        .try_inverse()
        .unwrap();
    let beta = &ols * &y * smoother.transpose();
    let rss = (&y - &x * &beta).norm_squared();
    // Fitted values as a linear function of all values.
    let trace = (&x * &ols).kronecker(&smoother).trace();
    let total = (N * m) as f64;
    let gcv = rss / total / (1.0 - trace / total).powi(2);
    Dense { beta, gcv }
}

fn slope_error(fit: &Fosr2dResult, beta: impl Fn(usize, usize) -> f64) -> f64 {
    let m1 = fit.grid.m1();
    (0..fit.grid.total())
        .map(|k| (fit.beta[(0, k)] - beta(k % m1, k / m1)).abs())
        .fold(0.0, f64::max)
}

#[test]
fn each_penalty_flattens_its_own_axis() {
    for (m1, m2) in [(12, 12), (12, 9), (7, 11)] {
        let g = grid(m1, m2);
        let z = predictors();
        let wave = |k: usize| (1.3 * k as f64).sin();
        // Straight along the other axis, so the other penalty must not change anything.
        let along_s = |a: usize, b: usize| wave(a) * (1.0 + 0.2 * b as f64);
        let along_t = |a: usize, b: usize| wave(b) * (1.0 + 0.2 * a as f64);
        let y_s = surfaces(&g, 0.0, along_s);
        let y_t = surfaces(&g, 0.0, along_t);

        let kept = fosr_2d(&y_s, &z, &g, 0.0, 1e4).unwrap();
        assert!(slope_error(&kept, along_s) < 1e-8, "{m1}x{m2}");
        let kept = fosr_2d(&y_t, &z, &g, 1e4, 0.0).unwrap();
        assert!(slope_error(&kept, along_t) < 1e-8, "{m1}x{m2}");

        // A large penalty leaves the least-squares line along its axis.
        let flat = fosr_2d(&y_s, &z, &g, 1e7, 0.0).unwrap();
        let centre = (m1 - 1) as f64 / 2.0;
        let mean = (0..m1).map(wave).sum::<f64>() / m1 as f64;
        let sxx: f64 = (0..m1).map(|a| (a as f64 - centre).powi(2)).sum();
        let sxy: f64 = (0..m1).map(|a| (a as f64 - centre) * wave(a)).sum();
        let line =
            |a: usize, b: usize| (mean + sxy / sxx * (a as f64 - centre)) * (1.0 + 0.2 * b as f64);
        assert!(slope_error(&flat, line) < 1e-4, "{m1}x{m2}");
    }
}

#[test]
fn fit_and_gcv_agree_with_dense_matrices() {
    let z = predictors();
    for (m1, m2) in [(5, 5), (6, 4), (4, 7)] {
        let g = grid(m1, m2);
        let beta = |a: usize, b: usize| (a as f64 * 0.8).sin() + 0.3 * (b as f64).cos();
        let y = surfaces(&g, 0.4, beta);
        for (ls, lt) in [(0.0, 0.0), (0.3, 0.0), (0.0, 2.0), (0.7, 40.0), (1e3, 1e-3)] {
            let fit = fosr_2d(&y, &z, &g, ls, lt).unwrap();
            let dense = dense_fit(&y, &g, ls, lt);
            for k in 0..g.total() {
                assert!((fit.intercept[k] - dense.beta[(0, k)]).abs() < 1e-9);
                for j in 0..2 {
                    assert!((fit.beta[(j, k)] - dense.beta[(j + 1, k)]).abs() < 1e-9);
                }
            }
            let ratio = fit.gcv / dense.gcv;
            assert!((ratio - 1.0).abs() < 1e-9, "{m1}x{m2} {ls} {lt}: {ratio}");
        }
    }
}

#[test]
fn negative_lambda_selects_the_smallest_gcv() {
    let z = predictors();
    let g = grid(6, 5);
    let candidates = [0.0, 1e-6, 1e-4, 1e-2, 0.1, 1.0, 10.0, 100.0, 1000.0];
    // Rough along s, straight along t.
    let beta = |a: usize, b: usize| 3.0 * (2.0 * a as f64).sin() + 0.2 * b as f64;
    let y = surfaces(&g, 0.5, beta);
    let mut best = (0.0, 0.0, f64::INFINITY);
    for ls in candidates {
        for lt in candidates {
            let gcv = dense_fit(&y, &g, ls, lt).gcv;
            if gcv < best.2 {
                best = (ls, lt, gcv);
            }
        }
    }
    let fit = fosr_2d(&y, &z, &g, -1.0, -1.0).unwrap();
    assert_eq!((fit.lambda_s, fit.lambda_t), (best.0, best.1));
    assert!((fit.gcv / best.2 - 1.0).abs() < 1e-9);
    assert!(fit.lambda_t > 10.0 * fit.lambda_s, "{:?}", best);

    // One fixed, one selected.
    let fit = fosr_2d(&y, &z, &g, 0.25, -1.0).unwrap();
    let of = |lt: f64| dense_fit(&y, &g, 0.25, lt).gcv;
    let expected = candidates
        .into_iter()
        .min_by(|a, b| of(*a).total_cmp(&of(*b)));
    assert_eq!((fit.lambda_s, Some(fit.lambda_t)), (0.25, expected));
}

#[test]
fn automatic_smoothing_comes_closer_to_the_truth() {
    let z = predictors();
    for (m1, m2) in [(12, 12), (14, 9)] {
        let g = grid(m1, m2);
        let beta = |a: usize, b: usize| {
            let (s, t) = (g.argvals_s[a], g.argvals_t[b]);
            (3.0 * s).sin() + s * t
        };
        let y = surfaces(&g, 0.5, beta);
        let squared_error = |fit: &Fosr2dResult| -> f64 {
            (0..g.total())
                .map(|k| (fit.beta[(0, k)] - beta(k % m1, k / m1)).powi(2))
                .sum()
        };
        let raw = fosr_2d(&y, &z, &g, 0.0, 0.0).unwrap();
        let smooth = fosr_2d(&y, &z, &g, -1.0, -1.0).unwrap();
        assert!(smooth.lambda_s > 0.0 && smooth.lambda_t > 0.0);
        let ratio = squared_error(&smooth) / squared_error(&raw);
        assert!(ratio < 0.3, "{m1}x{m2}: {ratio}");

        // Predictions use the smoothed surfaces in the same order of the points.
        let p = predict_fosr_2d(&smooth, &z).unwrap();
        for (a, b) in p.as_slice().iter().zip(smooth.fitted.as_slice()) {
            assert!((a - b).abs() < 1e-12);
        }
    }
}
