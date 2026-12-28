//! `fregre_quantile` against `quantreg::rq` in R, a search over all vertices and the optimality conditions (GH #129).

use fdars_core::helpers::simpsons_weights;
use fdars_core::matrix::FdMatrix;
use fdars_core::scalar_on_function::{
    fregre_l1_with_argvals, fregre_quantile, predict_fregre_quantile, CrossingQuantiles,
    FregreQuantileResult,
};
use fdars_core::FdarError;
use rand::prelude::*;
use std::f64::consts::TAU;

/// Curves `a sin(2πt) + b t²` at the points `t`.
fn curves(ab: &[(f64, f64)], t: &[f64]) -> FdMatrix {
    let mut x = FdMatrix::zeros(ab.len(), t.len());
    for (i, (a, b)) in ab.iter().enumerate() {
        for (j, t) in t.iter().enumerate() {
            x[(i, j)] = a * (TAU * t).sin() + b * t * t;
        }
    }
    x
}

fn grid(m: usize, power: f64) -> Vec<f64> {
    (0..m)
        .map(|j| (j as f64 / (m - 1) as f64).powf(power))
        .collect()
}

struct Example {
    ab: Vec<(f64, f64)>,
    z: FdMatrix,
    y: Vec<f64>,
}

/// The data of the R script: `i <- 0:40; a <- sin(1.3*i); b <- 0.5*cos(2.1*i); z <- 10*sin(5.1*i);
/// y <- 4 + 2*a - b + 0.1*z + (1 + 0.5*a)*sin(17*i)`.
fn example() -> Example {
    let u: Vec<f64> = (0..41).map(f64::from).collect();
    let ab: Vec<_> = u
        .iter()
        .map(|u| ((1.3 * u).sin(), 0.5 * (2.1 * u).cos()))
        .collect();
    let z: Vec<f64> = u.iter().map(|u| 10.0 * (5.1 * u).sin()).collect();
    let y = (0..41)
        .map(|i| {
            let (a, b) = ab[i];
            4.0 + 2.0 * a - b + 0.1 * z[i] + (1.0 + 0.5 * a) * (17.0 * u[i]).sin()
        })
        .collect();
    let z = FdMatrix::from_column_major(z, 41, 1).unwrap();
    Example { ab, z, y }
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * (1.0 + b.abs())
}

const LEVELS: [f64; 3] = [0.1, 0.5, 0.77];

/// quantreg 6.1: `f <- rq(y ~ a + b + z, tau)`, `f$rho` and `1 - f$rho / rq(y ~ 1, tau)$rho`. The FPC scores of the
/// curves span the same space as a and b, so fitted values, loss and the integrals of β with the curves agree.
#[test]
fn agrees_with_quantreg() {
    let e = example();
    // Intercept and effects of a, b and z.
    let expected = [
        [
            3.0667406791375,
            1.5149344891798,
            -0.9154483975185,
            0.1025396054760,
        ],
        [
            4.1763546129728,
            2.1116465817881,
            -0.5553000984097,
            0.1197590377334,
        ],
        [
            4.74406225743068,
            2.45764197132121,
            -0.69082676555261,
            0.09462288067699,
        ],
    ];
    let loss = [4.032587979029, 12.75941413647, 8.61052737795];
    let r1 = [0.678079089984, 0.5974456197916, 0.6729597868819];
    // Also on an uneven grid: the integrals of β with the curves are the same.
    for t in [grid(21, 1.0), grid(40, 1.3)] {
        let x = curves(&e.ab, &t);
        let fit = fregre_quantile(&x, &e.y, &t, Some(&e.z), 2, &LEVELS).unwrap();
        for (l, c) in expected.iter().enumerate() {
            for (i, (a, b)) in e.ab.iter().enumerate() {
                let q = c[0] + c[1] * a + c[2] * b + c[3] * e.z[(i, 0)];
                assert!(close(fit.fitted_values[(i, l)], q, 1e-10), "{l} {i}");
            }
            assert!(close(fit.gamma[(l, 0)], c[3], 1e-10));
            assert!(close(fit.check_loss[l], loss[l], 1e-10));
            assert!(close(fit.pseudo_r_squared[l], r1[l], 1e-10));
            // Curves (1, 0) and (0, 1) minus the zero curve.
            let shape = curves(&[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)], &t);
            let zero = FdMatrix::zeros(3, 1);
            let p = predict_fregre_quantile(&fit, &shape, Some(&zero), CrossingQuantiles::Keep)
                .unwrap();
            assert!(close(p[(0, l)], c[0], 1e-10));
            assert!(close(p[(1, l)] - p[(0, l)], c[1], 1e-10));
            assert!(close(p[(2, l)] - p[(0, l)], c[2], 1e-10));
        }
    }
    // The same with the integral ∫ β(t, τ) x(t) dt.
    let t = grid(21, 1.0);
    let fit = fregre_quantile(&curves(&e.ab, &t), &e.y, &t, Some(&e.z), 2, &LEVELS).unwrap();
    let w = simpsons_weights(&t);
    for (l, c) in expected.iter().enumerate() {
        let sine: f64 = (0..21)
            .map(|j| w[j] * fit.beta_t[(l, j)] * (TAU * t[j]).sin())
            .sum();
        assert!(close(sine, c[1], 1e-10), "{sine}");
    }
}

/// `predict(rq(y ~ a + b + z, tau), ...)` for a = 0.3, b = 0.1, z = 1 and a = -3, b = 2, z = -4. The second one is far
/// from the data, and its quantiles cross.
#[test]
fn predictions_and_crossing_quantiles() {
    let e = example();
    let t = grid(21, 1.0);
    let fit = fregre_quantile(&curves(&e.ab, &t), &e.y, &t, Some(&e.z), 2, &LEVELS).unwrap();
    let new = curves(&[(0.3, 0.1), (-3.0, 2.0)], &t);
    let z = FdMatrix::from_column_major(vec![1.0, -4.0], 2, 1).unwrap();
    let raw = predict_fregre_quantile(&fit, &new, Some(&z), CrossingQuantiles::Keep).unwrap();
    let expected = [
        [3.532215791616, 4.874077615402, 5.506895052949],
        [-3.719118005343, -3.748221480145, -4.389008710346],
    ];
    for i in 0..2 {
        for l in 0..3 {
            assert!(close(raw[(i, l)], expected[i][l], 1e-10), "{i} {l}");
        }
    }
    let sorted =
        predict_fregre_quantile(&fit, &new, Some(&z), CrossingQuantiles::Rearrange).unwrap();
    assert_eq!(sorted.row(0), raw.row(0));
    assert_eq!(sorted.row(1), [raw[(1, 2)], raw[(1, 1)], raw[(1, 0)]]);
}

/// Solution of a linear system with three unknowns by Cramer's rule, or `None` if it is nearly singular.
fn solve3(a: [[f64; 3]; 3], y: [f64; 3]) -> Option<[f64; 3]> {
    let det = |a: &[[f64; 3]; 3]| {
        a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
            - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
            + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
    };
    let d = det(&a);
    let replaced = |j: usize| {
        let mut b = a;
        (0..3).for_each(|i| b[i][j] = y[i]);
        det(&b) / d
    };
    (d.abs() > 1e-9).then(|| [replaced(0), replaced(1), replaced(2)])
}

fn loss_of(rows: &[[f64; 3]], y: &[f64], b: [f64; 3], tau: f64) -> f64 {
    let residual = |(x, y): (&[f64; 3], &f64)| y - x[0] * b[0] - x[1] * b[1] - x[2] * b[2];
    let loss = |r: f64| if r < 0.0 { (tau - 1.0) * r } else { tau * r };
    rows.iter().zip(y).map(residual).map(loss).sum()
}

/// The minimum over all points where three residuals are 0, in the coordinates (mean of the fitted values, scores).
/// Among equal minima the lexicographically smallest one, as documented.
fn best_vertex(rows: &[[f64; 3]], y: &[f64], tau: f64) -> (f64, [f64; 3]) {
    let n = y.len();
    let mut vertices = Vec::new();
    for i in 0..n {
        for j in 0..i {
            for k in 0..j {
                if let Some(b) = solve3([rows[i], rows[j], rows[k]], [y[i], y[j], y[k]]) {
                    vertices.push((loss_of(rows, y, b, tau), b));
                }
            }
        }
    }
    let smallest = vertices.iter().map(|v| v.0).fold(f64::INFINITY, f64::min);
    let mut minima = vertices
        .iter()
        .filter(|v| v.0 <= smallest + 1e-9)
        .map(|v| v.1);
    let first = minima.next().unwrap();
    let best = minima.fold(first, |best, b| {
        let difference = (0..3).map(|j| b[j] - best[j]).find(|d| d.abs() > 1e-7);
        if difference.is_some_and(|d| d < 0.0) {
            b
        } else {
            best
        }
    });
    (smallest, best)
}

/// Small samples, most with ties and several minima, against all vertices.
#[test]
fn exact_minimum_and_choice_among_several() {
    let t = grid(11, 1.0);
    let levels = [0.05, 0.25, 0.5, 0.7];
    let mut rng = StdRng::seed_from_u64(7);
    let mut checked = 0;
    for case in 0..60 {
        let n = rng.gen_range(6..11);
        let mut value = |round: bool| {
            let v = rng.gen_range(-2.5..2.5_f64);
            if round {
                v.round()
            } else {
                v
            }
        };
        let ab: Vec<_> = (0..n)
            .map(|_| (value(case % 3 == 0), value(case % 3 == 0)))
            .collect();
        let y: Vec<f64> = (0..n).map(|_| value(case % 3 < 2)).collect();
        let Ok(fit) = fregre_quantile(&curves(&ab, &t), &y, &t, None, 2, &levels) else {
            continue; // Collinear integers.
        };
        // The scores have mean 0, so the intercept is the mean of the fitted values.
        let s = &fit.fpca.scores;
        let rows: Vec<[f64; 3]> = (0..n).map(|i| [1.0, s[(i, 0)], s[(i, 1)]]).collect();
        for (l, &tau) in levels.iter().enumerate() {
            let (loss, b) = best_vertex(&rows, &y, tau);
            assert!(close(fit.check_loss[l], loss, 1e-10), "case {case} {tau}");
            for j in 0..3 {
                assert!(
                    close(fit.coefficients[(l, j)], b[j], 1e-8),
                    "case {case} {tau} {b:?}"
                );
            }
            checked += 1;
        }
    }
    assert!(checked > 150, "{checked}");
}

/// Optimality of a fit without ties: exactly p residuals are 0, and with weights τ for positive and τ - 1 for negative
/// residuals there are weights in [τ - 1, τ] for the zero ones, so that the weighted rows of the design sum to 0.
fn assert_optimal(fit: &FregreQuantileResult, z: &FdMatrix, scale: f64) {
    let (n, p) = (z.nrows(), 1 + fit.ncomp + z.ncols());
    let x = nalgebra::DMatrix::from_fn(n, p, |i, j| match j {
        0 => 1.0,
        j if j <= fit.ncomp => fit.fpca.scores[(i, j - 1)],
        j => z[(i, j - 1 - fit.ncomp)],
    });
    for (l, &tau) in fit.levels.iter().enumerate() {
        let r = fit.residuals.column(l);
        let (zero, other): (Vec<usize>, Vec<usize>) =
            (0..n).partition(|&i| r[i].abs() < 1e-9 * scale);
        assert_eq!(zero.len(), p, "{tau}");
        let mut sum = nalgebra::DVector::zeros(p);
        for i in other {
            sum += x.row(i).transpose() * if r[i] > 0.0 { tau } else { tau - 1.0 };
        }
        let basis = nalgebra::DMatrix::from_fn(p, p, |j, k| x[(zero[k], j)]);
        let weights = basis.lu().solve(&-sum).unwrap();
        for w in weights.iter() {
            assert!(*w >= tau - 1.0 - 1e-9 && *w <= tau + 1e-9, "{tau}: {w}");
        }
        // The share of responses below the quantile is near the level.
        let below = r.iter().filter(|&&r| r < -1e-9 * scale).count() as f64;
        assert!(below <= tau * n as f64 && below >= tau * n as f64 - p as f64);
    }
}

#[test]
fn optimality_conditions_in_any_units() {
    let n = 300;
    let mut rng = StdRng::seed_from_u64(3);
    let ab: Vec<_> = (0..n)
        .map(|_| (rng.gen::<f64>(), rng.gen::<f64>()))
        .collect();
    let z: Vec<f64> = (0..2 * n).map(|_| rng.gen::<f64>()).collect();
    let y: Vec<f64> = (0..n).map(|i| ab[i].0 + z[i] * rng.gen::<f64>()).collect();
    let levels = [0.013, 0.2, 0.5, 0.905];
    let t = grid(31, 1.4);
    let x = curves(&ab, &t);
    let z = FdMatrix::from_column_major(z, n, 2).unwrap();
    let fit = fregre_quantile(&x, &y, &t, Some(&z), 2, &levels).unwrap();
    assert_optimal(&fit, &z, 1.0);
    for unit in [1e-100, 1e-9, 1e9] {
        let scaled = |v: &[f64]| v.iter().map(|v| v * unit).collect::<Vec<_>>();
        let x = FdMatrix::from_column_major(scaled(x.as_slice()), n, 31).unwrap();
        let f = fregre_quantile(&x, &scaled(&y), &t, Some(&z), 2, &levels).unwrap();
        for (a, b) in f.check_loss.iter().zip(&fit.check_loss) {
            assert!(close(a / unit, *b, 1e-10), "{unit}");
        }
        for (a, b) in f.beta_t.as_slice().iter().zip(fit.beta_t.as_slice()) {
            assert!(close(*a, *b, 1e-8), "{unit}: {a} {b}");
        }
    }
}

#[test]
fn does_not_depend_on_the_order_of_the_curves() {
    let mut rng = StdRng::seed_from_u64(12);
    let ab: Vec<_> = (0..60)
        .map(|i| (f64::from(i % 4), f64::from(i % 5)))
        .collect();
    let y: Vec<f64> = ab
        .iter()
        .map(|(a, b)| a - b + f64::from(rng.gen_range(0..4)))
        .collect();
    let t = grid(11, 1.0);
    let expected = fregre_quantile(&curves(&ab, &t), &y, &t, None, 2, &[0.25, 0.5]).unwrap();
    for _ in 0..10 {
        let mut order: Vec<usize> = (0..60).collect();
        order.shuffle(&mut rng);
        let ab: Vec<_> = order.iter().map(|&i| ab[i]).collect();
        let y: Vec<f64> = order.iter().map(|&i| y[i]).collect();
        let fit = fregre_quantile(&curves(&ab, &t), &y, &t, None, 2, &[0.25, 0.5]).unwrap();
        for (k, &i) in order.iter().enumerate() {
            for l in 0..2 {
                assert!(close(
                    fit.fitted_values[(k, l)],
                    expected.fitted_values[(i, l)],
                    1e-9
                ));
            }
        }
    }
}

/// `fregre_l1` minimizes the same loss for the median with reweighted least squares, not exactly.
#[test]
fn median_is_not_worse_than_fregre_l1() {
    let e = example();
    let t = grid(21, 1.0);
    let x = curves(&e.ab, &t);
    let exact = fregre_quantile(&x, &e.y, &t, Some(&e.z), 2, &[0.5]).unwrap();
    let l1 = fregre_l1_with_argvals(&x, &e.y, &t, Some(&e.z), 2).unwrap();
    let l1_loss = l1.residuals.iter().map(|r| r.abs()).sum::<f64>() / 2.0;
    assert!(exact.check_loss[0] <= l1_loss + 1e-12);
    assert!(l1_loss < 1.001 * exact.check_loss[0]);
}

/// The estimated quantiles of a model with known ones.
#[test]
fn recovers_known_quantiles() {
    let n = 2000;
    let mut rng = StdRng::seed_from_u64(21);
    let ab: Vec<_> = (0..n)
        .map(|_| (rng.gen::<f64>(), rng.gen::<f64>()))
        .collect();
    // Uniform errors with a width of 1 + a.
    let y: Vec<f64> = ab
        .iter()
        .map(|(a, b)| 2.0 * b + (1.0 + a) * rng.gen::<f64>())
        .collect();
    let t = grid(21, 1.0);
    let levels = [0.1, 0.5, 0.9];
    let fit = fregre_quantile(&curves(&ab, &t), &y, &t, None, 2, &levels).unwrap();
    for (i, (a, b)) in ab.iter().enumerate() {
        for (l, tau) in levels.iter().enumerate() {
            let truth = 2.0 * b + (1.0 + a) * tau;
            assert!((fit.fitted_values[(i, l)] - truth).abs() < 0.15);
        }
    }
}

#[test]
fn constant_responses() {
    let e = example();
    let t = grid(21, 1.0);
    let x = curves(&e.ab, &t);
    let fit = fregre_quantile(&x, &[7.3; 41], &t, Some(&e.z), 2, &LEVELS).unwrap();
    assert!(fit
        .fitted_values
        .as_slice()
        .iter()
        .all(|f| (f - 7.3).abs() < 1e-12));
    assert_eq!(fit.pseudo_r_squared, [0.0; 3]);
}

#[test]
fn invalid_input_is_an_error() {
    let e = example();
    let t = grid(21, 1.0);
    let x = curves(&e.ab, &t);
    let fit = |x: &FdMatrix, y: &[f64], z: &FdMatrix, k: usize, levels: &[f64]| {
        fregre_quantile(x, y, &t, Some(z), k, levels)
    };
    for levels in [
        &[][..],
        &[0.0],
        &[1.0],
        &[f64::NAN],
        &[-0.1],
        &[0.5, 0.5],
        &[0.5, 0.2],
    ] {
        let err = fit(&x, &e.y, &e.z, 2, levels).unwrap_err();
        assert!(
            matches!(
                err,
                FdarError::InvalidParameter {
                    parameter: "levels",
                    ..
                }
            ),
            "{err}"
        );
    }
    for bad in [f64::NAN, f64::INFINITY] {
        let (mut x2, mut y2, mut z2) = (x.clone(), e.y.clone(), e.z.clone());
        x2[(1, 1)] = bad;
        y2[0] = bad;
        z2[(5, 0)] = bad;
        assert!(fit(&x2, &e.y, &e.z, 2, &[0.5]).is_err());
        assert!(fit(&x, &y2, &e.z, 2, &[0.5]).is_err());
        assert!(fit(&x, &e.y, &z2, 2, &[0.5]).is_err());
    }
    // The curves have two components, and a constant or repeated covariate is collinear.
    assert!(fit(&x, &e.y, &e.z, 3, &[0.5]).is_err());
    let constant = FdMatrix::from_column_major(vec![3.0; 41], 41, 1).unwrap();
    assert!(fit(&x, &e.y, &constant, 2, &[0.5]).is_err());
    let twice = [e.z.as_slice(), e.z.as_slice()].concat();
    let twice = FdMatrix::from_column_major(twice, 41, 2).unwrap();
    assert!(fit(&x, &e.y, &twice, 2, &[0.5]).is_err());
    let same = FdMatrix::from_column_major(vec![1.0; 41 * 21], 41, 21).unwrap();
    assert!(fit(&same, &e.y, &e.z, 1, &[0.5]).is_err());
    // As many coefficients as curves.
    let few = curves(&e.ab[..4], &t);
    let z = FdMatrix::from_column_major(e.z.as_slice()[..4].to_vec(), 4, 1).unwrap();
    let err = fit(&few, &e.y[..4], &z, 2, &[0.5]).unwrap_err();
    assert!(matches!(err, FdarError::InvalidDimension { .. }), "{err}");
    // Sizes.
    assert!(fregre_quantile(&x, &e.y, &t[..20], None, 2, &[0.5]).is_err());
    assert!(fregre_quantile(&x, &e.y[..40], &t, None, 2, &[0.5]).is_err());

    let ok = fit(&x, &e.y, &e.z, 2, &[0.5]).unwrap();
    let keep = CrossingQuantiles::Keep;
    assert!(predict_fregre_quantile(&ok, &x, None, keep).is_err());
    assert!(predict_fregre_quantile(&ok, &FdMatrix::zeros(41, 20), Some(&e.z), keep).is_err());
    let mut x2 = x.clone();
    x2[(0, 0)] = f64::NAN;
    assert!(predict_fregre_quantile(&ok, &x2, Some(&e.z), keep).is_err());
}

/// The number of components can be selected, and the fitted values are the predictions for the training curves.
#[test]
fn selected_components_and_training_predictions() {
    let e = example();
    let t = grid(21, 1.0);
    let x = curves(&e.ab, &t);
    let fit = fregre_quantile(&x, &e.y, &t, Some(&e.z), 0, &LEVELS).unwrap();
    assert!((1..=2).contains(&fit.ncomp), "{}", fit.ncomp);
    let p = predict_fregre_quantile(&fit, &x, Some(&e.z), CrossingQuantiles::Keep).unwrap();
    for (a, b) in p.as_slice().iter().zip(fit.fitted_values.as_slice()) {
        assert!(close(*a, *b, 1e-10));
    }
}
