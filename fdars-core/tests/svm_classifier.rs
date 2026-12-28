//! `fclassif_svm` against `svm` of the R package e1071, the exact solution of small problems and closed forms (GH #133).

use fdars_core::classification::{
    fclassif_cv, fclassif_cv_with_config, fclassif_svm, fclassif_svm_fit, ClassifCvConfig,
    ClassifFit, ClassifMethod, SvmConfig, SvmKernel, SvmModel, SvmScaling,
};
use fdars_core::explain_generic::{generic_pdp, generic_shap_values, FpcPredictor, TaskType};
use fdars_core::matrix::FdMatrix;
use fdars_core::FdarError;
use rand::prelude::*;

/// Curves `a + b t` at 5 points.
fn lines(a: &[f64], b: &[f64]) -> FdMatrix {
    let mut x = FdMatrix::zeros(a.len(), 5);
    for i in 0..a.len() {
        for j in 0..5 {
            x[(i, j)] = a[i] + b[i] * j as f64 / 4.0;
        }
    }
    x
}

fn constant_curves(levels: &[f64]) -> FdMatrix {
    lines(levels, &vec![0.0; levels.len()])
}

fn column(z: &[f64]) -> FdMatrix {
    FdMatrix::from_column_major(z.to_vec(), z.len(), 1).unwrap()
}

fn scaled(x: &FdMatrix, factor: f64) -> FdMatrix {
    let values = x.as_slice().iter().map(|v| factor * v).collect();
    FdMatrix::from_column_major(values, x.nrows(), x.ncols()).unwrap()
}

/// The data of the R script: `i <- 0:59; y <- i %% 3; a <- sin(1.3*i) + 0.8*y; b <- 2*cos(2.1*i) - 1.5*(y == 1);
/// z <- 100*(sin(3.7*i) + 0.6*(y == 2)); X <- cbind(prcomp(cbind(a, b) %*% t(chol(G)))$x, z)` with the Gram matrix G of
/// 1 and t on [0, 1].
fn example() -> (FdMatrix, Vec<usize>, FdMatrix) {
    let y: Vec<usize> = (0..60).map(|i| i % 3).collect();
    let u: Vec<f64> = (0..60).map(f64::from).collect();
    let indicator = |i: usize, c: usize| f64::from(u8::from(y[i] == c));
    let a: Vec<f64> = (0..60)
        .map(|i| (1.3 * u[i]).sin() + 0.8 * y[i] as f64)
        .collect();
    let b: Vec<f64> = (0..60)
        .map(|i| 2.0 * (2.1 * u[i]).cos() - 1.5 * indicator(i, 1))
        .collect();
    let z: Vec<f64> = (0..60)
        .map(|i| 100.0 * ((3.7 * u[i]).sin() + 0.6 * indicator(i, 2)))
        .collect();
    (lines(&a, &b), y, column(&z))
}

fn config(kernel: SvmKernel, cost: f64, scaling: SvmScaling) -> SvmConfig {
    let mut config = SvmConfig::default();
    config.kernel = kernel;
    config.cost = cost;
    config.scaling = scaling;
    config
}

fn rbf(gamma: f64) -> SvmKernel {
    SvmKernel::Rbf { gamma: Some(gamma) }
}

fn model(fit: &ClassifFit) -> &SvmModel {
    match &fit.method {
        ClassifMethod::Svm(model) => model,
        other => panic!("{other:?}"),
    }
}

/// Decision values of the training curves (one vector per curve).
fn decisions(fit: &ClassifFit, z: Option<&FdMatrix>) -> Vec<Vec<f64>> {
    let features = |i: usize| [fit.fpca_scores.row(i), z.map_or(Vec::new(), |z| z.row(i))].concat();
    (0..fit.fpca_scores.nrows())
        .map(|i| model(fit).decision_values(&features(i)))
        .collect()
}

fn assert_close(got: &[f64], reference: &[f64], tolerance: f64) {
    assert_eq!(got.len(), reference.len());
    for (g, r) in got.iter().zip(reference) {
        assert!(
            (g - r).abs() < tolerance,
            "{got:?} instead of {reference:?}"
        );
    }
}

/// Largest violation of the optimality conditions, from the decision values alone.
fn violation(fit: &ClassifFit, y: &[usize], z: Option<&FdMatrix>) -> f64 {
    let (model, f) = (model(fit), decisions(fit, z));
    let mut largest = 0.0_f64;
    for (k, machine) in model.machines.iter().enumerate() {
        let sum: f64 = machine.coefficients.iter().sum();
        assert!(sum.abs() < 1e-9 * model.cost.max(1.0));
        for i in 0..y.len() {
            let sign = match y[i] {
                c if c == machine.classes.0 => 1.0,
                c if c == machine.classes.1 => -1.0,
                _ => continue,
            };
            let row = model.support_indices.iter().position(|&s| s == i);
            let multiplier = sign * row.map_or(0.0, |row| machine.coefficients[row]);
            assert!((0.0..=model.cost).contains(&multiplier));
            let margin = sign * f[i][k] - 1.0;
            largest = largest.max(if multiplier == 0.0 {
                -margin
            } else if multiplier == model.cost {
                margin
            } else {
                margin.abs()
            });
        }
    }
    largest
}

/// e1071 1.7, `svm(X, factor(y), tolerance = 1e-9, shrinking = FALSE, …)`: decision values of the first three curves
/// for 0/1, 0/2 and 1/2, objectives of the three pairs, number of support vectors.
#[test]
fn decision_values_as_in_e1071() {
    let (x, y, z) = example();
    let cases = [
        (
            config(SvmKernel::Linear, 1.0, SvmScaling::UnitVariance),
            [
                1.039624, 1.088318, -4.070243, -1.000000, -2.695129, 0.878056, -0.342748,
                -1.538164, -1.000000,
            ],
            [-0.390496, -1.371258, -2.784835],
            15,
        ),
        (
            SvmConfig::default(),
            [
                1.219084, 1.180003, -1.254991, -1.004613, -1.100323, 0.768937, -0.090182,
                -1.116743, -1.000000,
            ],
            [-3.078216, -4.944997, -7.008528],
            32,
        ),
        (
            config(rbf(0.5), 50.0, SvmScaling::UnitVariance),
            [
                1.111424, 1.009591, -0.894845, -1.000000, -0.790941, 1.000000, -0.085221,
                -1.086508, -1.020155,
            ],
            [-3.424479, -4.733501, -6.630680],
            33,
        ),
        (
            config(rbf(1e-4), 2.0, SvmScaling::None),
            [
                0.686893, 0.034311, -0.476341, 0.998273, 0.609558, 0.175883, -0.483712, -1.097957,
                -1.000000,
            ],
            [-74.365485, -59.579432, -57.469695],
            57,
        ),
    ];
    for (config, values, objectives, n_support) in cases {
        let fit = fclassif_svm_fit(&x, &y, Some(&z), 2, &config).unwrap();
        assert_close(&decisions(&fit, Some(&z))[..3].concat(), &values, 2e-5);
        let machines = &model(&fit).machines;
        assert_close(
            &machines.iter().map(|m| m.objective).collect::<Vec<_>>(),
            &objectives,
            2e-6,
        );
        assert_eq!(model(&fit).support_indices.len(), n_support);
        assert!(violation(&fit, &y, Some(&z)) < 1.1e-6);
        assert!(machines
            .iter()
            .all(|m| m.violation <= 1e-6 && m.iterations > 0));
        assert!(fit.result.probabilities.is_none());
        if config.scaling == SvmScaling::UnitVariance {
            assert_eq!(fit.result.predicted, y);
        }
    }
}

/// Solution of a linear system by elimination with pivoting, `None` if it is singular.
fn eliminate(mut a: Vec<Vec<f64>>) -> Option<Vec<f64>> {
    let n = a.len();
    for k in 0..n {
        let p = (k..n).max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs()))?;
        a.swap(k, p);
        if a[k][k].abs() < 1e-10 {
            return None;
        }
        for i in (0..n).filter(|&i| i != k) {
            let factor = a[i][k] / a[k][k];
            let pivot = a[k].clone();
            a[i].iter_mut()
                .zip(&pivot)
                .for_each(|(v, p)| *v -= factor * p);
        }
    }
    Some((0..n).map(|k| a[k][n] / a[k][k]).collect())
}

/// Smallest objective of the dual problem over all choices of multipliers at 0, at the cost, and in between.
fn exhaustive_minimum(kernel: &[Vec<f64>], signs: &[f64], cost: f64) -> f64 {
    let n = signs.len();
    let mut best = f64::INFINITY;
    for code in 0..3_usize.pow(n as u32) {
        let state: Vec<usize> = (0..n).map(|i| code / 3_usize.pow(i as u32) % 3).collect();
        let free: Vec<usize> = (0..n).filter(|&i| state[i] == 2).collect();
        let mut b: Vec<f64> = (0..n)
            .map(|i| if state[i] == 1 { signs[i] * cost } else { 0.0 })
            .collect();
        if !free.is_empty() {
            let mut system: Vec<Vec<f64>> = free
                .iter()
                .map(|&i| {
                    let fixed: f64 = (0..n).map(|j| kernel[i][j] * b[j]).sum();
                    let mut row: Vec<f64> = free.iter().map(|&j| kernel[i][j]).collect();
                    row.extend([1.0, signs[i] - fixed]);
                    row
                })
                .collect();
            let mut last = vec![1.0; free.len()];
            last.extend([0.0, -b.iter().sum::<f64>()]);
            system.push(last);
            let Some(solution) = eliminate(system) else {
                continue;
            };
            free.iter().zip(solution).for_each(|(&i, v)| b[i] = v);
        }
        let feasible = (0..n).all(|i| (-1e-9..=cost + 1e-9).contains(&(signs[i] * b[i])));
        if feasible && b.iter().sum::<f64>().abs() < 1e-9 {
            let quadratic: f64 = (0..n)
                .flat_map(|i| (0..n).map(move |j| (i, j)))
                .map(|(i, j)| b[i] * kernel[i][j] * b[j])
                .sum();
            best = best.min(0.5 * quadratic - b.iter().zip(signs).map(|(b, s)| b * s).sum::<f64>());
        }
    }
    best
}

#[test]
fn small_problems_have_the_exact_minimum() {
    let mut rng = StdRng::seed_from_u64(11);
    for round in 0..60 {
        let n = 4 + round % 4;
        let mut uniform = || {
            (0..n)
                .map(|_| rng.gen_range(-1.0..1.0))
                .collect::<Vec<f64>>()
        };
        let (a, b, c) = (uniform(), uniform(), uniform());
        let y: Vec<usize> = (0..n)
            .map(|i| if i < 2 { i } else { usize::from(c[i] > 0.0) })
            .collect();
        let cost = [0.1, 1.0, 10.0, 1000.0][round % 3 + usize::from(round > 30)];
        let gamma = 0.8;
        // The radial kernel has full rank, so the enumeration contains the solution.
        let config = config(rbf(gamma), cost, SvmScaling::None);
        let fit = fclassif_svm_fit(&lines(&a, &b), &y, None, 2, &config).unwrap();
        let scores: Vec<Vec<f64>> = (0..n).map(|i| fit.fpca_scores.row(i)).collect();
        let square =
            |u: &[f64], v: &[f64]| u.iter().zip(v).map(|(u, v)| (u - v).powi(2)).sum::<f64>();
        let kernel: Vec<Vec<f64>> = scores
            .iter()
            .map(|u| {
                scores
                    .iter()
                    .map(|v| (-gamma * square(u, v)).exp())
                    .collect()
            })
            .collect();
        let signs: Vec<f64> = y.iter().map(|&c| 1.0 - 2.0 * c as f64).collect();
        let exact = exhaustive_minimum(&kernel, &signs, cost);
        let got = model(&fit).machines[0].objective;
        assert!(
            (got - exact).abs() < 1e-5 * (1.0 + exact.abs()),
            "{round}: {got} instead of {exact}"
        );
        assert!(violation(&fit, &y, None) < 1.1e-6);
    }
}

/// Without overlap and with a large cost the boundary is in the middle of the gap. With a very small cost every curve of
/// the smaller class has the largest multiplier.
#[test]
fn very_large_and_very_small_costs() {
    let x = constant_curves(&[0.0, 1.0, 3.0, 4.0, 5.0]);
    let y = [0, 0, 1, 1, 1];
    for cost in [1e2, 1e6, 1e12] {
        let fit = fclassif_svm_fit(
            &x,
            &y,
            None,
            1,
            &config(SvmKernel::Linear, cost, SvmScaling::None),
        );
        let fit = fit.unwrap();
        let values: Vec<f64> = decisions(&fit, None).concat();
        assert_close(&values, &[2.0, 1.0, -1.0, -2.0, -3.0], 1e-5);
        assert_eq!(model(&fit).support_indices, [1, 2]);
        assert!((model(&fit).machines[0].objective + 0.5).abs() < 1e-5);
    }
    for kernel in [SvmKernel::Linear, rbf(0.3)] {
        let fit =
            fclassif_svm_fit(&x, &y, None, 1, &config(kernel, 1e-9, SvmScaling::None)).unwrap();
        let machine = &model(&fit).machines[0];
        let positive: Vec<f64> = machine
            .coefficients
            .iter()
            .copied()
            .filter(|&b| b > 0.0)
            .collect();
        assert_eq!(positive, [1e-9; 2]);
        assert_eq!(fit.result.predicted, [1; 5]);
    }
}

/// Steps with two curves alone need more than 10 million iterations here.
#[test]
fn overlapping_classes_with_a_large_cost() {
    let mut rng = StdRng::seed_from_u64(5);
    let mut uniform = |shift: f64| {
        (0..120)
            .map(|i| rng.gen_range(-1.0..1.0) + shift * f64::from(i % 2))
            .collect::<Vec<f64>>()
    };
    let (a, b, z) = (uniform(0.6), uniform(0.0), uniform(0.4));
    let y: Vec<usize> = (0..120).map(|i| i % 2).collect();
    let (x, z) = (lines(&a, &b), column(&z));
    for cost in [1e3, 1e5, 1e7] {
        let config = config(SvmKernel::Linear, cost, SvmScaling::UnitVariance);
        let fit = fclassif_svm_fit(&x, &y, Some(&z), 2, &config).unwrap();
        // The tolerance, or 1e-14 times the sum of the terms of a decision value.
        let limit = 2e-6_f64.max(1e-11 * cost);
        assert!(violation(&fit, &y, Some(&z)) < limit);
        assert!(model(&fit).machines[0].iterations < 1_000_000);
    }
}

#[test]
fn equal_curves_in_different_classes() {
    let x = constant_curves(&[0.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0]);
    let y = [0, 0, 1, 0, 1, 1, 1];
    for kernel in [SvmKernel::Linear, rbf(0.5), rbf(50.0)] {
        for cost in [0.1, 1.0, 1e4] {
            let fit = fclassif_svm_fit(
                &x,
                &y,
                None,
                1,
                &config(kernel, cost, SvmScaling::UnitVariance),
            );
            let fit = fit.unwrap();
            assert!(violation(&fit, &y, None) < 1.1e-6);
            // Not the classes: some decision values are 0 except for rounding errors.
            let f = decisions(&fit, None).concat();
            assert_close(&[f[1], f[3], f[4]], &[f[2], f[4], f[5]], 1e-9);
        }
    }
    // The curves of all classes are the same: the intercept decides for the larger class.
    let same = constant_curves(&[2.0; 5]);
    for kernel in [SvmKernel::Linear, SvmConfig::default().kernel] {
        let r = fclassif_svm(
            &same,
            &[0, 1, 1, 0, 1],
            None,
            1,
            &config(kernel, 1.0, SvmScaling::UnitVariance),
        );
        assert_eq!(r.unwrap().predicted, [1; 5]);
    }
}

#[test]
fn scaled_features_have_no_units() {
    let (x, y, z) = example();
    for kernel in [SvmKernel::Linear, SvmConfig::default().kernel] {
        let config = config(kernel, 3.0, SvmScaling::UnitVariance);
        let base = fclassif_svm_fit(&x, &y, Some(&z), 2, &config).unwrap();
        let values = decisions(&base, Some(&z)).concat();
        for (curves, covariate) in [(1e-9, 1e6), (1e9, 1e-9)] {
            let (x, z) = (scaled(&x, curves), scaled(&z, covariate));
            let fit = fclassif_svm_fit(&x, &y, Some(&z), 2, &config).unwrap();
            assert_close(&decisions(&fit, Some(&z)).concat(), &values, 1e-4);
        }
        // Components without variance and a constant covariate change nothing, also gamma.
        let levels = constant_curves(x.column(2));
        let constant = column(&[7.0; 60]);
        let one = fclassif_svm_fit(&levels, &y, None, 1, &config).unwrap();
        let more = fclassif_svm_fit(&levels, &y, Some(&constant), 3, &config).unwrap();
        assert_close(
            &decisions(&more, Some(&constant)).concat(),
            &decisions(&one, None).concat(),
            1e-4,
        );
    }
    // Without scaling, the default gamma follows the units of the curves.
    let config = config(SvmConfig::default().kernel, 3.0, SvmScaling::None);
    let base = fclassif_svm_fit(&x, &y, None, 2, &config).unwrap();
    let fit = fclassif_svm_fit(&scaled(&x, 1e-7), &y, None, 2, &config).unwrap();
    assert_close(
        &decisions(&fit, None).concat(),
        &decisions(&base, None).concat(),
        1e-4,
    );
}

/// With small costs often no multiplier is between the bounds. One that differs from a bound by rounding errors must not
/// decide on the intercept, which then would depend on the order of the curves.
#[test]
fn decision_values_do_not_depend_on_the_order() {
    let mut rng = StdRng::seed_from_u64(3);
    for round in 0..200 {
        let n = 12 + 2 * (round % 20);
        let mut uniform = || {
            (0..n)
                .map(|_| rng.gen_range(-1.0..1.0))
                .collect::<Vec<f64>>()
        };
        let (mut a, mut b) = (uniform(), uniform());
        let mut y: Vec<usize> = (0..n)
            .map(|i| usize::from(a[i] + 0.7 * b[i] > 0.0))
            .collect();
        y[0] = 0;
        y[1] = 1;
        let cost = [0.0171, 0.0533, 0.237, 0.71][round / 5 % 4];
        let config = config(SvmKernel::Linear, cost, SvmScaling::UnitVariance);
        let values = |a: &[f64], b: &[f64], y: &[usize]| {
            decisions(
                &fclassif_svm_fit(&lines(a, b), y, None, 2, &config).unwrap(),
                None,
            )
            .concat()
        };
        let forward = values(&a, &b, &y);
        a.reverse();
        b.reverse();
        y.reverse();
        let mut backward = values(&a, &b, &y);
        backward.reverse();
        assert_close(&forward, &backward, 1e-5);
    }
}

/// Every class gets one vote: the first class is taken in any order of the curves.
#[test]
fn ties_do_not_depend_on_the_order() {
    let angles: Vec<f64> = (0..3)
        .map(|c| 2.0 * std::f64::consts::PI * f64::from(c) / 3.0)
        .collect();
    // Three classes of two curves that are rotated by 120 degrees against each other. So at the center 0 beats 1, 1 beats
    // 2 and 2 beats 0, or all the other way round.
    let mut a = Vec::new();
    let mut b = Vec::new();
    for angle in &angles {
        for (radius, turn) in [(1.0, 0.0), (3.0, 0.9)] {
            // Coordinates for the orthonormal functions 1 and sqrt(12) (t - 1/2).
            let (u, v) = (radius * (angle + turn).cos(), radius * (angle + turn).sin());
            a.push(u - 3.0_f64.sqrt() * v);
            b.push(12.0_f64.sqrt() * v);
        }
    }
    let y = [0, 0, 1, 1, 2, 2];
    let config = config(SvmKernel::Linear, 100.0, SvmScaling::None);
    let center = lines(&[0.0], &[0.0]);
    let classify = |order: &[usize]| {
        let pick = |v: &[f64]| order.iter().map(|&i| v[i]).collect::<Vec<f64>>();
        let labels: Vec<usize> = order.iter().map(|&i| y[i]).collect();
        let fit =
            fclassif_svm_fit(&lines(&pick(&a), &pick(&b)), &labels, None, 2, &config).unwrap();
        let scores = fit.project(&center).row(0);
        let votes: Vec<bool> = model(&fit)
            .decision_values(&scores)
            .iter()
            .map(|v| *v > 0.0)
            .collect();
        (votes, fit.predict_from_scores(&scores, None))
    };
    let (votes, class) = classify(&[0, 1, 2, 3, 4, 5]);
    // 0/1, 0/2, 1/2: a cycle.
    assert!(
        votes == [true, false, true] || votes == [false, true, false],
        "{votes:?}"
    );
    assert_eq!(class, 0.0);
    for order in [[5, 4, 3, 2, 1, 0], [2, 4, 0, 3, 5, 1]] {
        assert_eq!(classify(&order), (votes.clone(), 0.0));
    }
}

#[test]
fn cross_validation_explanations_and_labels() {
    let (x, y, z) = example();
    let t = [0.0, 0.25, 0.5, 0.75, 1.0];
    let mut cv = ClassifCvConfig::default();
    cv.method = "svm".to_string();
    cv.ncomp = 2;
    let default = fclassif_cv_with_config(&x, &t, &y, Some(&z), &cv).unwrap();
    assert_eq!(
        default,
        fclassif_cv(&x, &t, &y, Some(&z), "svm", 2, 5, 42).unwrap()
    );
    assert!(default.error_rate < 0.15);
    // With a very small cost only the shares of the classes count.
    cv.svm.cost = 1e-9;
    assert!(
        fclassif_cv_with_config(&x, &t, &y, Some(&z), &cv)
            .unwrap()
            .error_rate
            > 0.5
    );
    cv.svm.cost = -1.0;
    let error = fclassif_cv_with_config(&x, &t, &y, Some(&z), &cv).unwrap_err();
    assert!(matches!(
        error,
        FdarError::InvalidParameter {
            parameter: "cost",
            ..
        }
    ));

    // The only curve of class 9 has no training curves in its fold, so it is the only error.
    let levels = constant_curves(&[0.0, 0.1, 0.2, 0.3, 9.0, 9.1, 9.2, 9.3, 50.0, 0.15]);
    let labels = [1, 1, 1, 1, 3, 3, 3, 3, 9, 1];
    let r = fclassif_cv(&levels, &t, &labels, None, "svm", 1, 5, 1).unwrap();
    assert!((r.error_rate - 0.1).abs() < 1e-12, "{r:?}");

    // Two classes with labels 4 and 8: the prediction is 0 or 1.
    let two: Vec<usize> = y.iter().map(|&c| if c == 0 { 4 } else { 8 }).collect();
    let fit = fclassif_svm_fit(&x, &two, Some(&z), 2, &SvmConfig::default()).unwrap();
    assert_eq!(fit.task_type(), TaskType::BinaryClassification);
    for i in 0..60 {
        let p = fit.predict_from_scores(&fit.fpca_scores.row(i), Some(&z.row(i)));
        assert_eq!(p, fit.result.predicted[i] as f64);
    }
    assert!(fit
        .predict_from_scores(&fit.fpca_scores.row(0), None)
        .is_nan());
    assert!(generic_pdp(&fit, &x, Some(&z), 0, 5).is_ok());
    assert!(generic_pdp(&fit, &x, None, 0, 5).is_err());
    assert!(generic_shap_values(&fit, &x, Some(&z), 20, 1).is_ok());
}

#[test]
fn invalid_input() {
    let (x, y, z) = example();
    let default = SvmConfig::default();
    let fit = |y: &[usize], ncomp, config: &SvmConfig| fclassif_svm(&x, y, Some(&z), ncomp, config);
    assert!(matches!(
        fit(&[3; 60], 2, &default),
        Err(FdarError::InvalidParameter { parameter: "y", .. })
    ));
    assert!(matches!(
        fit(&y, 0, &default),
        Err(FdarError::InvalidParameter {
            parameter: "ncomp",
            ..
        })
    ));
    assert!(matches!(
        fit(&y[1..], 2, &default),
        Err(FdarError::InvalidDimension { .. })
    ));
    let set = |change: &dyn Fn(&mut SvmConfig)| {
        let mut config = SvmConfig::default();
        change(&mut config);
        config
    };
    for (config, name) in [
        (set(&|c| c.cost = 0.0), "cost"),
        (set(&|c| c.cost = f64::INFINITY), "cost"),
        (set(&|c| c.kernel = rbf(f64::NAN)), "gamma"),
        (set(&|c| c.tolerance = 0.0), "tolerance"),
        (set(&|c| c.max_iterations = 0), "max_iterations"),
    ] {
        let error = fit(&y, 2, &config).unwrap_err();
        assert!(
            matches!(error, FdarError::InvalidParameter { parameter, .. } if parameter == name)
        );
    }
    let few = set(&|c| c.max_iterations = 3);
    assert!(matches!(
        fit(&y, 2, &few),
        Err(FdarError::ComputationFailed { .. })
    ));
}

#[cfg(feature = "serde")]
#[test]
fn saved_fits_and_options() {
    let (x, y, z) = example();
    let fit = fclassif_svm_fit(&x, &y, Some(&z), 2, &SvmConfig::default()).unwrap();
    let loaded: ClassifFit = serde_json::from_str(&serde_json::to_string(&fit).unwrap()).unwrap();
    assert_eq!(loaded.result.predicted, fit.result.predicted);
    assert_close(
        &decisions(&loaded, Some(&z)).concat(),
        &decisions(&fit, Some(&z)).concat(),
        1e-9,
    );
    let config: SvmConfig = serde_json::from_str("{\"cost\": 5.0}").unwrap();
    assert_eq!(
        config,
        self::config(SvmConfig::default().kernel, 5.0, SvmScaling::UnitVariance)
    );
}
