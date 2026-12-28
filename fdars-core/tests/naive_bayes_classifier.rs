//! `fclassif_naive_bayes` against `naiveBayes` of the R package e1071, the definition and closed forms (GH #133).

use fdars_core::classification::{
    fclassif_cv, fclassif_cv_with_config, fclassif_naive_bayes, fclassif_naive_bayes_fit,
    ClassifCvConfig, ClassifFit, ClassifMethod, NaiveBayesDensity, NaiveBayesModel,
};
use fdars_core::explain_generic::{generic_pdp, generic_shap_values, FpcPredictor, TaskType};
use fdars_core::matrix::FdMatrix;
use fdars_core::FdarError;

const DENSITIES: [NaiveBayesDensity; 2] = [NaiveBayesDensity::Gaussian, NaiveBayesDensity::Kernel];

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

fn model(fit: &ClassifFit) -> &NaiveBayesModel {
    match &fit.method {
        ClassifMethod::NaiveBayes(model) => model,
        other => panic!("{other:?}"),
    }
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

/// Features of curve `i`.
fn features(fit: &ClassifFit, i: usize, z: Option<&FdMatrix>) -> Vec<f64> {
    [fit.fpca_scores.row(i), z.map_or(Vec::new(), |z| z.row(i))].concat()
}

#[test]
fn posterior_probabilities_as_in_r() {
    let (x, y, z) = example();
    // e1071 1.7: predict(naiveBayes(X, factor(y)), X[1:3, ], type = "raw").
    let gaussian = [
        0.9987843977,
        0.0000732630,
        0.0011423393,
        0.0000561352,
        0.6204591363,
        0.3794847285,
        0.0000203870,
        0.0016794406,
        0.9983001723,
    ];
    // The products of mean(dnorm(u, x[y == c], bw.nrd0(x[y == c]))).
    let kernel = [
        0.9999530285,
        0.0000012508,
        0.0000457207,
        0.0000000003,
        0.5327066462,
        0.4672933536,
        0.0000000010,
        0.0001069114,
        0.9998930876,
    ];
    for (density, reference) in DENSITIES.into_iter().zip([gaussian, kernel]) {
        let fit = fclassif_naive_bayes_fit(&x, &y, Some(&z), 2, density).unwrap();
        let p = fit.result.probabilities.as_ref().unwrap();
        let first: Vec<f64> = (0..3).flat_map(|i| p.row(i)).collect();
        assert_close(&first, &reference, 1e-8);
        assert_close(
            &model(&fit).posterior(&features(&fit, 1, Some(&z))),
            &p.row(1),
            1e-12,
        );
        assert_eq!(fit.task_type(), TaskType::MulticlassClassification(3));
        assert_eq!(
            fit.predict_from_scores(&fit.fpca_scores.row(2), Some(&z.row(2))),
            2.0
        );
        assert!(fit
            .predict_from_scores(&fit.fpca_scores.row(2), None)
            .is_nan());
        assert_eq!(
            fit.result,
            fclassif_naive_bayes(&x, &y, Some(&z), 2, density).unwrap()
        );
    }
    let fit = fclassif_naive_bayes_fit(&x, &y, Some(&z), 2, NaiveBayesDensity::Kernel).unwrap();
    let bandwidths: Vec<f64> = model(&fit).bandwidths.iter().map(|b| b[2]).collect();
    assert_close(&bandwidths, &[34.99275269, 35.75418861, 36.53824036], 1e-7);
}

#[test]
fn probabilities_far_away_from_the_curves() {
    let x = constant_curves(&[-1.0, 0.0, 1.0, 3.0, 4.0, 5.0]);
    for density in DENSITIES {
        let fit = fclassif_naive_bayes_fit(&x, &[0, 0, 0, 1, 1, 1], None, 1, density).unwrap();
        for level in [1e3, 1e8, 1e100, 1e200, 1e300] {
            let ends = constant_curves(&[-level, level]);
            let scores = fit.project(&ends);
            let p: Vec<f64> = (0..2)
                .map(|i| fit.predict_from_scores(&scores.row(i), None))
                .collect();
            assert!(
                p.iter().all(|p| (0.0..=1.0).contains(p)),
                "{density:?} {level}: {p:?}"
            );
            if level < 1e100 {
                assert_eq!(p, [0.0, 1.0], "{density:?} {level}");
            }
        }
    }
}

/// Variances of 0: the pooled variance, or 1e-6 of the total one if all classes are constant.
#[test]
fn features_without_variance_in_a_class() {
    // Class 1 has one curve, and class 2 two equal ones. The levels of class 0 have variance 1, so the pooled variance
    // is 2 / (6 - 3).
    let x = constant_curves(&[-1.0, 0.0, 1.0, 5.0, 9.0, 9.0]);
    let y = [0, 0, 0, 1, 2, 2];
    let constant = column(&[7.0; 6]);
    let indicator = column(&[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
    for density in DENSITIES {
        let fit = fclassif_naive_bayes_fit(&x, &y, Some(&constant), 1, density).unwrap();
        let sds: Vec<f64> = model(&fit).class_sds.concat();
        let pooled = (2.0_f64 / 3.0).sqrt();
        assert_close(&sds, &[1.0, 0.0, pooled, 0.0, pooled, 0.0], 1e-12);
        assert_eq!(fit.result.predicted, y);

        // The constant covariate is ignored, whatever its new value.
        let scores = fit.fpca_scores.row(3);
        assert_eq!(fit.predict_from_scores(&scores, Some(&[7.0])), 1.0);
        assert_eq!(fit.predict_from_scores(&scores, Some(&[-1e9])), 1.0);

        // The total variance of the indicator is 0.3.
        let fit = fclassif_naive_bayes_fit(&x, &y, Some(&indicator), 1, density).unwrap();
        for sds in &model(&fit).class_sds {
            assert!((sds[1] - 0.3e-6_f64.sqrt()).abs() < 1e-15);
        }
        assert_eq!(
            fit.predict_from_scores(&fit.fpca_scores.row(0), Some(&[0.0])),
            0.0
        );
    }
    // Equal curves in both classes: only the shares are left.
    let same = constant_curves(&[2.0; 4]);
    let r =
        fclassif_naive_bayes(&same, &[0, 1, 1, 1], None, 1, NaiveBayesDensity::Gaussian).unwrap();
    assert_eq!(r.predicted, [1; 4]);
    assert_close(&r.probabilities.unwrap().row(0), &[0.25, 0.75], 1e-12);
}

#[test]
fn probabilities_do_not_depend_on_units() {
    let (x, y, z) = example();
    for density in DENSITIES {
        let base = fclassif_naive_bayes(&x, &y, Some(&z), 2, density).unwrap();
        for (curves, covariate) in [(1e-9, 1e6), (1e9, 1e-9)] {
            let (x, z) = (scaled(&x, curves), scaled(&z, covariate));
            let r = fclassif_naive_bayes(&x, &y, Some(&z), 2, density).unwrap();
            let p = |r: &fdars_core::ClassifResult| r.probabilities.clone().unwrap().into_vec();
            assert_close(&p(&r), &p(&base), 1e-9);
        }
    }
}

/// Class 1 lies on both sides of class 0, which normal densities with equal means hardly tell apart.
#[test]
fn cross_validation_uses_the_options() {
    let levels: Vec<f64> = (0..60)
        .map(|i| {
            let noise = 0.3 * (17.0 * f64::from(i)).sin();
            [2.0, 3.0, 2.0, 1.0][i as usize % 4] + noise
        })
        .collect();
    let y: Vec<usize> = (0..60).map(|i| [4, 7][i % 2]).collect();
    let (x, t) = (constant_curves(&levels), [0.0, 0.25, 0.5, 0.75, 1.0]);
    let mut config = ClassifCvConfig::default();
    config.method = "naive_bayes".to_string();
    config.ncomp = 1;
    let gaussian = fclassif_cv_with_config(&x, &t, &y, None, &config).unwrap();
    assert_eq!(
        gaussian,
        fclassif_cv(&x, &t, &y, None, "naive_bayes", 1, 5, 42).unwrap()
    );
    config.naive_bayes = NaiveBayesDensity::Kernel;
    assert_eq!(
        fclassif_cv_with_config(&x, &t, &y, None, &config)
            .unwrap()
            .error_rate,
        0.0
    );

    // The only curve of class 9 has no training curves in its fold, so it is the only error.
    let x = constant_curves(&[0.0, 0.1, 0.2, 0.3, 9.0, 9.1, 9.2, 9.3, 50.0, 0.15]);
    let y = [1, 1, 1, 1, 3, 3, 3, 3, 9, 1];
    let r = fclassif_cv(&x, &t, &y, None, "naive_bayes", 1, 5, 1).unwrap();
    assert!((r.error_rate - 0.1).abs() < 1e-12, "{r:?}");
}

#[test]
fn explanations_and_errors() {
    let (x, y, z) = example();
    let two: Vec<usize> = y.iter().map(|&c| usize::from(c > 0)).collect();
    for density in DENSITIES {
        let fit = fclassif_naive_bayes_fit(&x, &two, Some(&z), 2, density).unwrap();
        assert_eq!(fit.task_type(), TaskType::BinaryClassification);
        assert!(generic_pdp(&fit, &x, Some(&z), 0, 5).is_ok());
        assert!(generic_pdp(&fit, &x, None, 0, 5).is_err());
        assert!(generic_shap_values(&fit, &x, Some(&z), 20, 1).is_ok());

        let fit = |y: &[usize], ncomp| fclassif_naive_bayes(&x, y, Some(&z), ncomp, density);
        assert!(matches!(
            fit(&[3; 60], 2),
            Err(FdarError::InvalidParameter { parameter: "y", .. })
        ));
        assert!(matches!(
            fit(&y, 0),
            Err(FdarError::InvalidParameter {
                parameter: "ncomp",
                ..
            })
        ));
        assert!(matches!(
            fit(&y[1..], 2),
            Err(FdarError::InvalidDimension { .. })
        ));
        let huge = scaled(&z, 1e200);
        assert!(fclassif_naive_bayes(&x, &y, Some(&huge), 2, density).is_err());
    }
}

#[cfg(feature = "serde")]
#[test]
fn saved_fits_predict_the_same() {
    let (x, y, z) = example();
    for density in DENSITIES {
        let fit = fclassif_naive_bayes_fit(&x, &y, Some(&z), 2, density).unwrap();
        let loaded: ClassifFit =
            serde_json::from_str(&serde_json::to_string(&fit).unwrap()).unwrap();
        let v = features(&fit, 1, Some(&z));
        assert_close(
            &model(&loaded).posterior(&v),
            &model(&fit).posterior(&v),
            1e-12,
        );
    }
}
