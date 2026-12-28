//! Classes missing from a fold, the reported number of components, and input that was accepted without a word
//! (GH #150).

use fdars_core::classification::{
    fclassif_cv, fclassif_dd, fclassif_knn, fclassif_lda, fclassif_qda, knn_classify_from_distances,
};
use fdars_core::cv::{
    create_stratified_folds, cv_fdata, try_cv_fdata, CvFdataResult, CvMetrics, CvType,
};
use fdars_core::error::FdarError;
use fdars_core::matrix::FdMatrix;
use fdars_core::shapelet::{
    discover_shapelets, shapelet_transform, shapelet_transform_fit, ShapeletDiscoveryConfig,
};

const GRID: [f64; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];

fn constant_curves(levels: &[f64]) -> FdMatrix {
    let columns: Vec<f64> = (0..GRID.len()).flat_map(|_| levels.to_vec()).collect();
    FdMatrix::from_column_major(columns, levels.len(), GRID.len()).unwrap()
}

fn invalid_parameter<T: std::fmt::Debug>(result: Result<T, FdarError>) -> &'static str {
    match result.unwrap_err() {
        FdarError::InvalidParameter { parameter, .. } => parameter,
        other => panic!("{other}"),
    }
}

/// Leave-one-out: the only curve of a class cannot be predicted, whatever the position of the class. All
/// other curves are next to those of their class.
#[test]
fn a_class_without_training_curves_is_never_predicted() {
    let levels = [
        -101.0, -100.0, -99.0, -100.5, -99.5, 0.1, 99.0, 100.0, 101.0, 100.5, 99.5,
    ];
    for single in 0..3 {
        let class = |i: usize| match i {
            5 => single,
            0..=4 => (single + 1) % 3,
            _ => (single + 2) % 3,
        };
        let y: Vec<usize> = (0..11).map(class).collect();
        for method in ["lda", "qda", "knn", "kernel"] {
            let r = fclassif_cv(&constant_curves(&levels), &GRID, &y, None, method, 1, 11, 7);
            let r = r.unwrap();
            assert_eq!(
                r.fold_errors.iter().sum::<f64>(),
                1.0,
                "{method}, class {single}"
            );
        }
    }
}

/// Squared distances overflow. The class was the last one, here the one without training curves.
#[test]
fn infinite_distances_give_an_error_in_the_kernel_cv() {
    let x = constant_curves(&[-1.0, -1.1, 1.0, 1.1, 0.0].map(|v| v * 1e200));
    let r = fclassif_cv(&x, &GRID, &[0, 0, 1, 1, 2], None, "kernel", 1, 5, 7);
    assert!(
        matches!(r, Err(FdarError::ComputationFailed { .. })),
        "{r:?}"
    );
}

/// Curves beside all classes have depth 0 in each. They went to the last class.
#[test]
fn dd_uses_the_nearest_class_for_equal_depths() {
    // The curve at 50 is the only one of its class, so only this one is wrong when held out.
    let levels = [0.0, 1.0, 2.0, 3.0, 4.0, 10.0, 11.0, 12.0, 13.0, 14.0, 50.0];
    let y = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 2];
    let x = constant_curves(&levels);
    let r = fclassif_cv(&x, &GRID, &y, None, "dd", 1, 11, 7).unwrap();
    assert_eq!(r.fold_errors.iter().sum::<f64>(), 1.0);

    // In units of the spread 5 is nearer to the wide class: 5 / 2.6 to 25 / 26, against 5 / 0.026.
    let wide = [-10.0, -5.0, 0.0, 5.0, 10.0, 24.8, 24.9, 25.0, 25.1, 25.2];
    for (a, b) in [(0, 1), (1, 0)] {
        let y: Vec<usize> = (0..10).map(|i| if i < 5 { a } else { b }).collect();
        // The highest curve of a class has depth 0 in it.
        let r = fclassif_dd(&constant_curves(&wide), &y, None).unwrap();
        assert_eq!(r.predicted, y);
        let unit = wide.map(|v| v * 2f64.powi(-300));
        let small = fclassif_dd(&constant_curves(&unit), &y, None).unwrap();
        assert_eq!(small.predicted, y);
    }
}

/// Constant curves on 5 points have at most 5 components.
#[test]
fn ncomp_does_not_count_covariates() {
    let x = constant_curves(&[-6.0, -5.0, -4.0, -5.5, 4.0, 5.0, 6.0, 5.5, 0.1]);
    let y = [0, 0, 0, 0, 1, 1, 1, 1, 1];
    let values = (0..18).map(|i| f64::from(i * 7 % 11).sin()).collect();
    let z = FdMatrix::from_column_major(values, 9, 2).unwrap();
    for (requested, used) in [(2, 2), (5, 5), (6, 5), (50, 5)] {
        for z in [None, Some(&z)] {
            let results = [
                fclassif_lda(&x, &y, z, requested),
                fclassif_qda(&x, &y, z, requested),
                fclassif_knn(&x, &y, z, requested, 3),
            ];
            for r in results {
                assert_eq!(r.unwrap().ncomp, used, "{requested}, {}", z.is_some());
            }
        }
    }
}

fn classify(y: &[f64], prediction: f64) -> CvFdataResult {
    let x = constant_curves(&[0.0; 9]);
    let predict = move |_: &dyn std::any::Any, d: &FdMatrix| vec![prediction; d.nrows()];
    let fit = |_: &FdMatrix, _: &[f64]| -> Box<dyn std::any::Any> { Box::new(()) };
    let r = cv_fdata(&x, y, fit, predict, 3, 1, CvType::Classification, true, 1);
    let checked = try_cv_fdata(&x, y, fit, predict, 3, 1, CvType::Classification, true, 1);
    assert_eq!(checked.unwrap(), r);
    r
}

fn accuracy(metrics: &CvMetrics) -> (f64, &Vec<Vec<usize>>) {
    match metrics {
        CvMetrics::Classification {
            accuracy,
            confusion,
        } => (*accuracy, confusion),
        other => panic!("{other:?}"),
    }
}

/// These labels asked for up to 1e30 counts.
#[test]
fn large_labels_have_an_accuracy_but_no_confusion_matrix() {
    let y = |large: f64| [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, large, large, large];
    for large in [4096.0, 1e6, 1e15] {
        for (labels, prediction, expected) in [
            (y(large), 0.0, 6.0 / 9.0),
            (y(large), large, 3.0 / 9.0),
            (y(1.0), large, 0.0),
        ] {
            let r = classify(&labels, prediction);
            let (value, confusion) = accuracy(&r.metrics);
            assert_eq!(value, expected, "{large}");
            assert!(confusion.is_empty());
            assert_eq!(r.fold_metrics.len(), 3);
        }
    }
    let r = classify(&y(4095.0), 0.0);
    let (value, confusion) = accuracy(&r.metrics);
    assert_eq!(value, 6.0 / 9.0);
    assert_eq!((confusion.len(), confusion[4095][0]), (4096, 3));
}

#[test]
fn stratified_folds_depend_on_the_order_of_the_labels_only() {
    let small = [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 0, 1];
    let large = small.map(|c| [3, 1_000_000_007, usize::MAX][c]);
    for seed in 0..5 {
        assert_eq!(
            create_stratified_folds(12, &large, 3, seed),
            create_stratified_folds(12, &small, 3, seed)
        );
    }
}

#[test]
fn shapelets_reject_values_that_are_not_finite() {
    let mut x = FdMatrix::zeros(8, 12);
    for i in 0..8 {
        for j in 0..12 {
            x[(i, j)] = ((i * 5 + j * j * (1 + i % 2)) as f64 * 0.7).sin();
        }
    }
    let y: Vec<usize> = (0..8).map(|i| i % 2).collect();
    let mut config = ShapeletDiscoveryConfig::default();
    config.min_length = 3;
    config.max_length = 5;
    config.max_shapelets = 2;
    let fit = shapelet_transform_fit(&x, &y, &config).unwrap();
    assert_eq!(&fit.transform(&x).unwrap(), fit.features());
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        // At the start of a curve the distance was NaN, elsewhere the window was skipped.
        for j in [0, 6, 11] {
            let mut bad = x.clone();
            bad[(3, j)] = value;
            let discovered = discover_shapelets(&bad, &y, &config);
            assert_eq!(invalid_parameter(discovered), "data");
            let transformed = shapelet_transform(fit.shapelets(), &bad);
            assert_eq!(invalid_parameter(transformed), "data");
            assert_eq!(invalid_parameter(fit.transform(&bad)), "new_data");
            let fitted = shapelet_transform_fit(&bad, &y, &config);
            assert_eq!(invalid_parameter(fitted), "data");
        }
    }
}

#[test]
fn knn_rejects_negative_distances() {
    let y = [0, 0, 0, 1, 1, 1];
    let mut d = FdMatrix::zeros(6, 6);
    for i in 0..6 {
        for j in 0..6 {
            d[(i, j)] = (i as f64 - j as f64).abs();
        }
    }
    let valid = knn_classify_from_distances(&d, &y, 1).unwrap();
    // The diagonal is not used.
    d[(2, 2)] = -1.0;
    assert_eq!(knn_classify_from_distances(&d, &y, 1).unwrap(), valid);
    d[(0, 5)] = -1.0;
    let error = knn_classify_from_distances(&d, &y, 1).unwrap_err();
    assert!(error.to_string().contains("(0, 5)"), "{error}");
    assert_eq!(invalid_parameter(Err::<(), _>(error)), "dist_mat");
}
