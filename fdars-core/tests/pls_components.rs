//! PLS for the L2 inner product (GH #145).
//!
//! Loadings carried the integration weights, so a component was hardly removed; weights carried
//! them twice; and beta(t) was built from the weights instead of the rotation.

use fdars_core::fts::fplsr;
use fdars_core::matrix::FdMatrix;
use fdars_core::regression::{fdata_to_pls, PlsResult};
use fdars_core::scalar_on_function::{fregre_pls, predict_fregre_pls, PlsRegressionResult};
use fdars_core::wavelet::regression::{wcr, WcrConfig, WcrMethod};
use nalgebra::{DMatrix, DVector};

/// Pseudo-random values in [-0.5, 0.5), the same as in `golden_pls.py`.
fn rnd(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 33) as f64 / (1u64 << 31) as f64 - 0.5
        })
        .collect()
}

/// Independent values at every point: curves that span all m dimensions.
fn rough(n: usize, m: usize, seed: u64) -> FdMatrix {
    let v = rnd(n * m, seed);
    let mut x = FdMatrix::zeros(n, m);
    for i in 0..n {
        for j in 0..m {
            x[(i, j)] = v[i * m + j];
        }
    }
    x
}

/// Random combinations of `k` smooth functions of `(t - t0) / length`.
fn smooth(n: usize, t: &[f64], k: usize, seed: u64) -> FdMatrix {
    let c = rnd(n * k, seed);
    let length = t[t.len() - 1] - t[0];
    let mut x = FdMatrix::zeros(n, t.len());
    for i in 0..n {
        for (j, &tj) in t.iter().enumerate() {
            let u = (tj - t[0]) / length;
            x[(i, j)] = (0..k)
                .map(|l| c[i * k + l] * ((l + 1) as f64 * 1.3 * u + l as f64).cos())
                .sum();
        }
    }
    x
}

fn grids() -> Vec<(&'static str, Vec<f64>)> {
    let even = |m: usize, a: f64, b: f64| -> Vec<f64> {
        (0..m)
            .map(|j| a + (b - a) * j as f64 / (m - 1) as f64)
            .collect()
    };
    let mut gap = even(11, 0.0, 1.0);
    for t in &mut gap[6..] {
        *t += 1.0;
    }
    vec![
        ("even, 11 points", even(11, 0.0, 1.0)),
        ("even, 12 points", even(12, 0.0, 1.0)),
        ("years", even(11, 1990.0, 2020.0)),
        (
            "uneven",
            vec![2.0, 2.4, 3.0, 3.5, 4.2, 4.7, 5.5, 6.3, 7.0, 7.4, 8.0],
        ),
        ("gap", gap),
    ]
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn cosine(a: &[f64], b: &[f64]) -> f64 {
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
}

fn assert_close(actual: &[f64], expected: &[f64], tol: f64, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}");
    let size = expected.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!((a - e).abs() <= tol * size, "{what}[{i}]: {a} vs {e}");
    }
}

/// alpha + ∫ beta (x - mean) + z'gamma
fn integral_form(fit: &PlsRegressionResult, x: &FdMatrix, z: Option<&FdMatrix>) -> Vec<f64> {
    let (n, m) = x.shape();
    (0..n)
        .map(|i| {
            let functional: f64 = (0..m)
                .map(|j| {
                    fit.pls.integration_weights[j]
                        * fit.beta_t[j]
                        * (x[(i, j)] - fit.pls.x_means[j])
                })
                .sum();
            let scalar: f64 = (0..fit.gamma.len())
                .map(|k| z.unwrap()[(i, k)] * fit.gamma[k])
                .sum();
            fit.intercept + functional + scalar
        })
        .collect()
}

/// Fitted values of least squares on `[1, x]`.
fn least_squares(x: &FdMatrix, y: &[f64]) -> Vec<f64> {
    let (n, m) = x.shape();
    let a = DMatrix::from_fn(n, m + 1, |i, j| if j == 0 { 1.0 } else { x[(i, j - 1)] });
    let b = a
        .clone()
        .svd(true, true)
        .solve(&DVector::from_column_slice(y), 1e-10)
        .unwrap();
    (a * b).as_slice().to_vec()
}

fn assert_empty_from(pls: &PlsResult, used: usize, what: &str) {
    for k in 0..pls.scores.ncols() {
        for column in [
            pls.weights.column(k),
            pls.loadings.column(k),
            pls.scores.column(k),
        ] {
            assert_eq!(
                column.iter().all(|&v| v == 0.0),
                k >= used,
                "{what}: component {k}"
            );
            assert!(column.iter().all(|v| v.is_finite()), "{what}");
        }
    }
}

#[test]
fn scores_are_orthogonal_and_weights_have_unit_norm() {
    for (name, t) in grids() {
        for x in [rough(40, t.len(), 1), smooth(40, &t, 7, 1)] {
            let y = rnd(40, 2);
            let pls = fdata_to_pls(&x, &y, 5, &t).unwrap();
            for a in 0..5 {
                let w = pls.weights.column(a);
                let norm: f64 = (0..t.len())
                    .map(|j| pls.integration_weights[j] * w[j] * w[j])
                    .sum();
                assert!((norm - 1.0).abs() < 1e-12, "{name}: norm {norm}");
                for b in 0..a {
                    let c = cosine(pls.scores.column(a), pls.scores.column(b));
                    assert!(c.abs() < 1e-8, "{name}: scores {b} and {a}: cosine {c}");
                }
            }
        }
    }
}

/// The unit function with the largest covariance with y is X'y itself.
#[test]
fn first_weight_maximizes_covariance() {
    for (name, t) in grids() {
        let (n, m) = (40, t.len());
        let x = rough(n, m, 1);
        let y = rnd(n, 2);
        let pls = fdata_to_pls(&x, &y, 1, &t).unwrap();
        let best = dot(pls.scores.column(0), &y);
        for seed in 100..150 {
            // unit functions near the first weight, and far from it
            for size in [0.01, 10.0] {
                let r = rnd(m, seed);
                let v: Vec<f64> = (0..m).map(|j| pls.weights[(j, 0)] + size * r[j]).collect();
                let d = &pls.integration_weights;
                let norm = (0..m).map(|j| d[j] * v[j] * v[j]).sum::<f64>().sqrt();
                let cov: f64 = (0..n)
                    .map(|i| {
                        let s: f64 = (0..m)
                            .map(|j| (x[(i, j)] - pls.x_means[j]) * d[j] * v[j] / norm)
                            .sum();
                        s * y[i]
                    })
                    .sum();
                assert!(cov <= best * (1.0 + 1e-12), "{name}: {cov} > {best}");
            }
        }
    }
}

/// The same curves on another grid have the same scores, weights and beta(t).
#[test]
fn result_does_not_depend_on_the_grid() {
    let even = |m: usize| -> Vec<f64> { (0..m).map(|j| j as f64 / (m - 1) as f64).collect() };
    let fine = even(401);
    let bent: Vec<f64> = even(401).iter().map(|u| 0.3 * u + 0.7 * u * u).collect();
    let y = rnd(40, 2);
    let reference = fregre_pls(&smooth(40, &fine, 7, 1), &y, &fine, 3, None).unwrap();
    for t in [even(51), even(52), bent] {
        let fit = fregre_pls(&smooth(40, &t, 7, 1), &y, &t, 3, None).unwrap();
        for k in 0..3 {
            let what = format!("score {k}, {} points", t.len());
            assert_close(
                fit.pls.scores.column(k),
                reference.pls.scores.column(k),
                1e-3,
                &what,
            );
        }
        let ends = |f: &PlsRegressionResult| [f.beta_t[0], f.beta_t[f.beta_t.len() - 1]];
        assert_close(&ends(&fit), &ends(&reference), 1e-2, "beta at the ends");
    }
}

#[test]
fn project_gives_the_training_scores() {
    for (name, t) in grids() {
        let x = rough(40, t.len(), 1);
        let pls = fdata_to_pls(&x, &rnd(40, 2), 6, &t).unwrap();
        let again = pls.project(&x).unwrap();
        assert_close(again.as_slice(), pls.scores.as_slice(), 1e-12, name);
    }
}

#[test]
fn full_rank_fit_is_least_squares() {
    for (name, t) in grids() {
        let x = rough(40, t.len(), 1);
        let y = rnd(40, 2);
        let fit = fregre_pls(&x, &y, &t, t.len(), None).unwrap();
        assert_close(&fit.fitted_values, &least_squares(&x, &y), 1e-9, name);
    }
}

#[test]
fn r_squared_does_not_decrease() {
    for (name, t) in grids() {
        let x = rough(40, t.len(), 1);
        let y = rnd(40, 2);
        let mut last = 0.0;
        for ncomp in 1..=t.len() {
            let r2 = fregre_pls(&x, &y, &t, ncomp, None).unwrap().r_squared;
            assert!(r2 >= last - 1e-12, "{name}, {ncomp}: {r2} < {last}");
            last = r2;
        }
    }
}

#[test]
fn known_beta_is_recovered() {
    for (name, t) in grids() {
        let (n, m) = (200, t.len());
        let x = rough(n, m, 1);
        let u = |j: usize| (t[j] - t[0]) / (t[m - 1] - t[0]);
        let beta: Vec<f64> = (0..m).map(|j| (3.0 * u(j)).sin() + u(j)).collect();
        let d = fdata_to_pls(&x, &rnd(n, 2), 1, &t)
            .unwrap()
            .integration_weights;
        let y: Vec<f64> = (0..n)
            .map(|i| 1.5 + (0..m).map(|j| d[j] * beta[j] * x[(i, j)]).sum::<f64>())
            .collect();
        let fit = fregre_pls(&x, &y, &t, m, None).unwrap();
        assert_close(&fit.beta_t, &beta, 1e-7, name);
    }
}

#[test]
fn integral_form_fitted_values_and_predictions_agree() {
    for (name, t) in grids() {
        let x = rough(40, t.len(), 1);
        let new_x = rough(9, t.len(), 3);
        let y = rnd(40, 2);
        let z = rough(40, 2, 4);
        let new_z = rough(9, 2, 5);
        for ncomp in [1, 2, 4, t.len()] {
            for (z, new_z) in [(None, None), (Some(&z), Some(&new_z))] {
                let fit = fregre_pls(&x, &y, &t, ncomp, z).unwrap();
                let what = format!("{name}, {ncomp} components, covariates: {}", z.is_some());
                assert_close(&integral_form(&fit, &x, z), &fit.fitted_values, 1e-9, &what);
                let predicted = predict_fregre_pls(&fit, &x, z).unwrap();
                assert_close(&predicted, &fit.fitted_values, 1e-9, &what);
                let predicted = predict_fregre_pls(&fit, &new_x, new_z).unwrap();
                assert_close(&integral_form(&fit, &new_x, new_z), &predicted, 1e-9, &what);
            }
        }
    }
}

/// Stretching the domain by c divides beta(t) by c, and shifting it changes nothing.
#[test]
fn scaling_the_domain() {
    for (name, t) in grids() {
        let x = rough(40, t.len(), 1);
        let y = rnd(40, 2);
        let fit = fregre_pls(&x, &y, &t, 4, None).unwrap();
        for c in [1e-8, 365.25, 1e8] {
            let scaled: Vec<f64> = t.iter().map(|v| (v - t[0]) * c).collect();
            let other = fregre_pls(&x, &y, &scaled, 4, None).unwrap();
            let what = format!("{name}, factor {c}");
            assert_close(&other.fitted_values, &fit.fitted_values, 1e-8, &what);
            let back: Vec<f64> = other.beta_t.iter().map(|b| b * c).collect();
            assert_close(&back, &fit.beta_t, 1e-8, &what);
        }
    }
}

/// The unit of the curves does not matter, however small the numbers are.
#[test]
fn scaling_the_curves() {
    let (_, t) = grids().remove(3);
    let x = rough(40, t.len(), 1);
    let y = rnd(40, 2);
    let fit = fregre_pls(&x, &y, &t, 4, None).unwrap();
    for c in [1e-9, 1e9] {
        let scaled = x.as_slice().iter().map(|v| v * c).collect();
        let scaled = FdMatrix::from_column_major(scaled, 40, t.len()).unwrap();
        let other = fregre_pls(&scaled, &y, &t, 4, None).unwrap();
        assert_close(&other.fitted_values, &fit.fitted_values, 1e-9, "curves");
        let small_y: Vec<f64> = y.iter().map(|v| v * c).collect();
        let other = fregre_pls(&x, &small_y, &t, 4, None).unwrap();
        let back: Vec<f64> = other.fitted_values.iter().map(|v| v / c).collect();
        assert_close(&back, &fit.fitted_values, 1e-9, "response");
    }
}

/// Components after the data are used up are zero, and the fit is least squares.
#[test]
fn curves_of_low_rank() {
    for (name, t) in grids() {
        let y = rnd(40, 2);
        for rank in 1..=4 {
            for offset in [0.0, 1e4] {
                let mut x = smooth(40, &t, rank, 1);
                for v in x.as_mut_slice() {
                    *v += offset;
                }
                let what = format!("{name}, rank {rank}, offset {offset}");
                let pls = fdata_to_pls(&x, &y, 8, &t).unwrap();
                assert_eq!(pls.scores.shape(), (40, 8));
                assert_empty_from(&pls, rank, &what);
                let fit = fregre_pls(&x, &y, &t, 8, None).unwrap();
                let exact = least_squares(&smooth(40, &t, rank, 1), &y);
                assert_close(&fit.fitted_values, &exact, 1e-6, &what);
                assert_eq!(fit.ncomp, 8);
                assert_eq!(fit.coefficients.len(), 9);
                assert!(fit.coefficients[1 + rank..].iter().all(|&c| c == 0.0));
                let same = fregre_pls(&x, &y, &t, rank, None).unwrap();
                assert_eq!(fit.beta_t, same.beta_t, "{what}");
                assert_eq!((fit.aic, fit.bic), (same.aic, same.bic), "{what}");
                assert_eq!(fit.residual_se, same.residual_se, "{what}");
            }
        }
    }
}

/// y explained by one component although the curves have full rank.
#[test]
fn response_used_up() {
    let (_, t) = grids().remove(0);
    let m = t.len();
    // Orthogonal design: the columns of ±I have the same variance, so X'X is a multiple of the
    // identity; with D constant on the points used, one component is least squares.
    let mut x = FdMatrix::zeros(2 * m, m);
    for j in 0..m {
        x[(2 * j, j)] = 1.0;
        x[(2 * j + 1, j)] = -1.0;
    }
    let y: Vec<f64> = (0..2 * m)
        .map(|i| 3.0 + x[(i, 3)] - 2.0 * x[(i, 5)])
        .collect();
    let pls = fdata_to_pls(&x, &y, 4, &t).unwrap();
    assert_empty_from(&pls, 1, "one component explains y");
    let fit = fregre_pls(&x, &y, &t, 4, None).unwrap();
    assert_close(&fit.fitted_values, &y, 1e-12, "fitted");

    // A constant response, also one whose mean is not exact.
    for value in [0.0, 0.1, 1e6 + 0.1] {
        let y = vec![value; 2 * m];
        assert_empty_from(&fdata_to_pls(&x, &y, 3, &t).unwrap(), 0, "constant y");
        let fit = fregre_pls(&x, &y, &t, 3, None).unwrap();
        assert_close(&fit.fitted_values, &y, 1e-14, "constant y");
        assert!(fit.beta_t.iter().all(|&b| b == 0.0));
    }

    // Identical curves.
    let same = FdMatrix::from_column_major(vec![0.1; 20 * m], 20, m).unwrap();
    assert_empty_from(&fdata_to_pls(&same, &rnd(20, 2), 3, &t).unwrap(), 0, "same");
}

/// n curves have n - 1 components at most; the fit is then exact.
#[test]
fn as_many_components_as_curves() {
    let (_, t) = grids().remove(3);
    let x = rough(6, t.len(), 1);
    let y = rnd(6, 2);
    let pls = fdata_to_pls(&x, &y, 6, &t).unwrap();
    assert_empty_from(&pls, 5, "6 curves");
    let fit = fregre_pls(&x, &y, &t, 6, None).unwrap();
    assert_close(&fit.fitted_values, &y, 1e-9, "6 curves");
    assert_close(&integral_form(&fit, &x, None), &y, 1e-9, "6 curves");
}

#[test]
fn invalid_grids() {
    let x = rough(20, 5, 1);
    let y = rnd(20, 2);
    for t in [
        [1.0, 0.75, 0.5, 0.25, 0.0],
        [0.0, 0.0, 0.5, 0.7, 1.0],
        [0.0, 0.25, f64::NAN, 0.75, 1.0],
    ] {
        assert!(fdata_to_pls(&x, &y, 2, &t).is_err(), "{t:?}");
        assert!(fregre_pls(&x, &y, &t, 2, None).is_err(), "{t:?}");
    }
}

/// Curves of rank 2, more components asked for.
#[test]
fn forecast_and_wavelet_regression_with_low_rank() {
    let t: Vec<f64> = (0..32).map(|j| j as f64 / 31.0).collect();
    let x = smooth(30, &t, 2, 1);
    let forecast = fplsr(&x, 5, &t).unwrap();
    assert!(forecast.forecast.as_slice().iter().all(|v| v.is_finite()));
    let y = rnd(30, 2);
    let mut config = WcrConfig::default();
    config.method = WcrMethod::Pls;
    config.ncomp = 5;
    let fit = wcr(&x, &y, &config).unwrap();
    assert_close(&fit.fitted_values, &least_squares(&x, &y), 1e-8, "wcr");
    assert_eq!(fit.ncomp, 2);
}

fn check_reference(t: &[f64], w: &[f64], p: &[f64], s: &[f64], beta: &[f64], fitted: &[f64]) {
    let x = rough(14, t.len(), 11);
    let y = rnd(14, 12);
    let fit = fregre_pls(&x, &y, t, 3, None).unwrap();
    assert_close(fit.pls.weights.as_slice(), w, 1e-10, "weights");
    assert_close(fit.pls.loadings.as_slice(), p, 1e-10, "loadings");
    assert_close(fit.pls.scores.as_slice(), s, 1e-10, "scores");
    assert_close(&fit.beta_t, beta, 1e-10, "beta");
    assert_close(&fit.fitted_values, fitted, 1e-10, "fitted");
}

#[test]
fn agrees_with_scikit_learn() {
    let t = [2.0, 2.4, 3.0, 3.5, 4.2, 4.7, 5.5, 6.3, 7.0];
    check_reference(
        &t,
        &UNEVEN_WEIGHTS,
        &UNEVEN_LOADINGS,
        &UNEVEN_SCORES,
        &UNEVEN_BETA,
        &UNEVEN_FITTED,
    );
    let t: Vec<f64> = (0..8).map(|j| j as f64 / 7.0).collect();
    check_reference(
        &t,
        &EVEN_WEIGHTS,
        &EVEN_LOADINGS,
        &EVEN_SCORES,
        &EVEN_BETA,
        &EVEN_FITTED,
    );
}

// `PLSRegression(n_components=3, scale=False)` on `X * sqrt(D)`, weights, loadings and beta divided
// by `sqrt(D)`: .planning/quick/261224-dqs-gh-145-pls-removes-its-components-and-be/golden_pls.py
// scikit-learn 1.9.1, numpy 2.3.5, Python 3.14.10
#[rustfmt::skip]
const UNEVEN_WEIGHTS: [f64; 27] = [-0.085144902671265, -0.011480123564758, 0.28580779228347, 0.58589622573384, -0.51280954792981, -0.78744581248731, -0.14892844939434, 0.095932855340227, -0.20216202887247, 0.66805616028257, 0.92347838839849, 0.15104684139822, -0.23854427854747, -0.87783610966679, 0.06192233755545, 0.20117838835841, 0.067208970126528, -0.30181963887102, 1.1974593996493, -0.57515544548045, -0.15846872100734, -0.19292571620559, -1.0422735548639, 0.02652520628769, -0.0094420358392901, -0.48085178833655, 0.15462460514693];
#[rustfmt::skip]
const UNEVEN_LOADINGS: [f64; 27] = [-0.27325056146117, -0.27150543424292, 0.24327728766643, 0.65306352593171, -0.26563580785294, -0.8048813857103, -0.20557457516383, 0.077008716392247, -0.11717818263183, -0.41741112905124, 1.4448425553457, 0.29469481233269, -0.063661894832588, 0.066959054723557, 0.037877894982657, 0.20973736000394, 0.50308920741044, -0.44198301398195, -0.028793946276632, -0.56692977580734, 0.31720655171551, 0.021917591751864, -1.2007091572731, 0.20712545854146, 0.34517106779599, -0.74111073122954, 0.1736108362274];
#[rustfmt::skip]
const UNEVEN_SCORES: [f64; 42] = [-0.56866455571664, -0.23106421775809, -0.42213260987086, -0.44602854792411, -0.3178858788774, 0.3352571530268, 0.35208133766306, 0.26053299072022, -0.13796440960537, 0.48432829644779, 0.39733230470692, -0.20415118871608, 0.0024121930645071, 0.49594713283925, -0.16217997214976, 0.24132518991953, -0.24136645153171, 0.15906136389552, 0.071899978506004, -0.16353003224432, 0.15641817948472, 0.43135453385061, -0.17367479985091, -0.27281300433105, 0.015191050337711, 0.04860088039974, -0.019394968362968, -0.090891947923122, -0.19780064427043, -0.0026585999176326, 0.075113682745086, 0.019003359174657, -0.15078278199185, -0.030608661581984, -0.45031871845432, 0.12167838090453, 0.19044210015117, -0.13018380264059, 0.32926182425427, 0.017834010166251, 0.25379620995942, -0.044776358498569];
#[rustfmt::skip]
const UNEVEN_BETA: [f64; 9] = [1.164493255288, 0.60545052385148, 0.2986563058485, 0.14502392544286, -1.7724486829401, -0.55950494149133, 0.070874079862193, -0.092658665550675, -0.37957319712678];
#[rustfmt::skip]
const UNEVEN_FITTED: [f64; 14] = [-0.37239622189334, 0.11457880311039, -0.20312257808727, -0.032162579742734, -0.093104186524901, 0.18779871361132, 0.16031034660168, 0.53610033630548, 0.039549464999209, 0.16059255246766, 0.49070088459382, 0.037285732434502, 0.2262326537989, 0.30435339541101];
#[rustfmt::skip]
const EVEN_WEIGHTS: [f64; 24] = [-0.79040791527626, 0.77149259674223, 0.28408873642731, 0.55858346191317, -2.5171432737015, -0.93975301504675, 0.19545877892661, -0.43581608555856, -0.00095335883056316, -0.79872155057833, -2.0068707279113, 1.1670015058526, 0.16224293576929, -0.34667552120781, -0.79437677729802, -1.3746701336979, 2.0443305324737, 1.4951776268506, -0.34261835800654, 0.15316695455269, 0.15170466498623, 0.89507991121906, -0.2215441599436, -1.6686257121079];
#[rustfmt::skip]
const EVEN_LOADINGS: [f64; 24] = [-0.79003440898129, 1.0844151999758, 1.0703392289507, 0.10137638026563, -2.5807067042618, -0.80393270758771, 0.5066791897449, 0.10275127438405, -0.67130873120897, -1.2890044764056, -1.8945229185347, 1.1167766086434, 0.11249753717891, -0.64018071406311, -0.72173034587309, -0.82751193553382, 1.2523434584367, 1.3106651690866, -0.078821177507408, 0.35907592221534, -0.29687361859572, 1.6383025452184, -0.5325166755556, -1.7006287128924];
#[rustfmt::skip]
const EVEN_SCORES: [f64; 42] = [-0.17412212158368, 0.14603478633468, -0.017316502968198, -0.17179880609339, -0.1298586382631, 0.051560594772749, 0.034764658288953, 0.090517771455941, 0.0049988139940031, 0.023843874107994, -0.048662674968468, 0.083416355267239, 0.072785594641987, 0.033836295013291, -0.031840040054463, -0.089368267665775, -0.14618404940321, -0.08860605634608, 0.1210298899327, 0.043193404096687, 0.046660148877308, -0.10843378694061, -0.20628656258419, 0.072582497919196, 0.18189092271592, 0.063561162679038, 0.24358733272556, -0.10178659595208, 0.13758936526464, -0.010257342802546, -0.16917818417722, -0.13793575070557, 0.050864459357194, 0.12711899339214, -0.073446376404093, 0.047500451136468, 0.087123011963434, 0.020362395910609, 0.021092752520171, 0.14557596003721, -0.16861286288859, -0.077796872603852];
#[rustfmt::skip]
const EVEN_BETA: [f64; 8] = [-1.4034058466058, 1.7036151423547, -0.5058684397225, 1.9819925810381, -5.7830880065705, -2.196469984167, -0.024472513785523, -2.1421007082603];
#[rustfmt::skip]
const EVEN_FITTED: [f64; 14] = [-0.24473194824804, 0.37789733482945, -0.032380411223574, -0.32752967905213, -0.097046751352531, 0.26966316590473, 0.19121098542244, 0.26325533045794, 0.04329730253982, 0.20093199722467, 0.09833396725692, 0.35130812604539, 0.34460929320303, 0.1178986040776];
