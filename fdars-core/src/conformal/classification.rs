//! Split-conformal prediction sets for classification models.

use crate::classification::{
    append_scalar_covariates, classif_predict_probs, fclassif_knn_fit_with_argvals,
    fclassif_lda_fit_with_argvals, fclassif_naive_bayes_fit_with_argvals,
    fclassif_qda_fit_with_argvals, remap_labels, ClassifFit, NaiveBayesDensity,
};
use crate::cv::subset_vec;
use crate::elastic_regression::{
    elastic_logistic, logistic::check_sign_labels, try_predict_elastic_logistic,
    ElasticLogisticResult,
};
use crate::error::FdarError;
use crate::explain::{check_binary_labels, project_scores, subsample_rows};
use crate::explain_generic::FpcPredictor;
use crate::grid::{unit_grid, validate_argvals};
use crate::matrix::FdMatrix;
use crate::new_data::check_covariate_pair;
use crate::scalar_on_function::functional_logistic_with_argvals;

use super::{
    argmax, build_classification_result, check_finite_curves, check_scalar_covariates,
    compute_cal_scores, conformal_split, subset_vec_i8, subset_vec_usize, validate_split_inputs,
    ClassificationScore, ConformalClassificationResult, ConformalMethod,
};

/// Split-conformal prediction sets for functional classifiers (LDA / QDA / kNN / naive Bayes).
///
/// Splits data, refits the specified classifier on the proper-training subset,
/// computes non-conformity scores on calibration, then builds prediction sets
/// for test data.
///
/// The curves are assumed to be observed on a uniform grid on `[0, 1]`; use
/// [`conformal_classif_with_argvals`] for any other grid. A non-uniform grid changes the components.
///
/// The predicted classes and the sets have indices into the sorted distinct labels of `y`; these are
/// the labels themselves if `y` has the labels `0, 1, ..., G - 1`. A class without a curve in the
/// proper-training subset has probability 0.
///
/// # Arguments
/// * `covariates_train`, `covariates_test` — Scalar covariates of both data sets, or `None` for both.
///   They are features next to the FPC scores, as in
///   [`fclassif_lda`](crate::classification::fclassif_lda)
/// * `classifier` — One of `"lda"`, `"qda"`, `"knn"` or `"naive_bayes"` (with normal densities). There is no
///   `"svm"`: [`fclassif_svm`](crate::classification::fclassif_svm) has no class probabilities, only votes
/// * `k_nn` — Number of neighbors (only used if `classifier == "knn"`)
/// * `score_type` — [`ClassificationScore::Lac`] or [`ClassificationScore::Aps`]
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has fewer than 4 observations,
/// `test_data` is empty, `y` length differs from the number of rows in `data`,
/// `data` and `test_data` have different numbers of columns, or the covariates are given for only
/// one of the two data sets, have different columns, or do not have one row per curve.
/// Returns [`FdarError::InvalidParameter`] if `cal_fraction` or `alpha` is not in (0, 1),
/// `classifier` is not one of `"lda"`, `"qda"`, `"knn"` or `"naive_bayes"`, or a curve or covariate has NaN or
/// infinite values.
/// Returns [`FdarError::ComputationFailed`] if the classifier fitting fails.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn conformal_classif(
    data: &FdMatrix,
    y: &[usize],
    test_data: &FdMatrix,
    covariates_train: Option<&FdMatrix>,
    covariates_test: Option<&FdMatrix>,
    ncomp: usize,
    classifier: &str,
    k_nn: usize,
    score_type: ClassificationScore,
    cal_fraction: f64,
    alpha: f64,
    seed: u64,
) -> Result<ConformalClassificationResult, FdarError> {
    conformal_classif_with_argvals(
        data,
        y,
        &unit_grid(data.ncols()),
        test_data,
        covariates_train,
        covariates_test,
        ncomp,
        classifier,
        k_nn,
        score_type,
        cal_fraction,
        alpha,
        seed,
    )
}

/// [`conformal_classif`] for curves observed on the grid `argvals`.
///
/// The classifier is refitted on `argvals`; training and test curves share the grid.
///
/// `argvals` are the m evaluation points; the other arguments are those of [`conformal_classif`],
/// which this function reproduces bit for bit on the uniform grid on `[0, 1]`.
///
/// # Errors
///
/// In addition to the errors of [`conformal_classif`], returns [`FdarError::InvalidDimension`] if
/// `argvals.len() != m` and [`FdarError::InvalidParameter`] if `argvals` is not finite and
/// strictly increasing.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn conformal_classif_with_argvals(
    data: &FdMatrix,
    y: &[usize],
    argvals: &[f64],
    test_data: &FdMatrix,
    covariates_train: Option<&FdMatrix>,
    covariates_test: Option<&FdMatrix>,
    ncomp: usize,
    classifier: &str,
    k_nn: usize,
    score_type: ClassificationScore,
    cal_fraction: f64,
    alpha: f64,
    seed: u64,
) -> Result<ConformalClassificationResult, FdarError> {
    let n = data.nrows();
    validate_split_inputs(n, test_data.nrows(), cal_fraction, alpha)?;
    if y.len() != n {
        return Err(FdarError::InvalidDimension {
            parameter: "y",
            expected: format!("{n}"),
            actual: format!("{}", y.len()),
        });
    }
    if data.ncols() != test_data.ncols() {
        return Err(FdarError::InvalidDimension {
            parameter: "test_data",
            expected: format!("{} columns", data.ncols()),
            actual: format!("{} columns", test_data.ncols()),
        });
    }

    validate_argvals(argvals, data.ncols())?;
    check_covariate_pair(
        (covariates_train, n, "covariates_train"),
        (covariates_test, test_data.nrows(), "covariates_test"),
    )?;
    check_finite_curves(
        (data, covariates_train, "covariates_train"),
        (test_data, covariates_test, "covariates_test"),
    )?;
    let (labels, n_classes) = remap_labels(y);

    let (proper_idx, cal_idx) = conformal_split(n, cal_fraction, seed);

    let proper_data = subsample_rows(data, &proper_idx);
    let proper_y = subset_vec_usize(&labels, &proper_idx);
    let proper_cov = covariates_train.map(|c| subsample_rows(c, &proper_idx));

    // Fit classifier on proper-training
    let fit: ClassifFit = match classifier {
        "lda" => fclassif_lda_fit_with_argvals(
            &proper_data,
            &proper_y,
            argvals,
            proper_cov.as_ref(),
            ncomp,
        )?,
        "qda" => fclassif_qda_fit_with_argvals(
            &proper_data,
            &proper_y,
            argvals,
            proper_cov.as_ref(),
            ncomp,
        )?,
        "knn" => fclassif_knn_fit_with_argvals(
            &proper_data,
            &proper_y,
            argvals,
            proper_cov.as_ref(),
            ncomp,
            k_nn,
        )?,
        "naive_bayes" => fclassif_naive_bayes_fit_with_argvals(
            &proper_data,
            &proper_y,
            argvals,
            proper_cov.as_ref(),
            ncomp,
            NaiveBayesDensity::Gaussian,
        )?,
        "svm" => {
            return Err(FdarError::InvalidParameter {
                parameter: "classifier",
                message: "'svm' has no class probabilities, only votes, so the prediction sets would \
                          mostly hold either one class or all; use 'lda', 'qda', 'knn' or 'naive_bayes'"
                    .to_string(),
            })
        }
        _ => {
            return Err(FdarError::InvalidParameter {
                parameter: "classifier",
                message: format!(
                    "unknown classifier '{classifier}', expected 'lda', 'qda', 'knn' or 'naive_bayes'"
                ),
            })
        }
    };

    // Get calibration probabilities
    let cal_data = subsample_rows(data, &cal_idx);
    let cal_cov = covariates_train.map(|c| subsample_rows(c, &cal_idx));
    let probs = |curves: &FdMatrix, covariates: Option<&FdMatrix>| {
        let features = append_scalar_covariates(&fit.try_project(curves)?, covariates);
        let probs = classif_predict_probs(&fit, &features);
        Ok::<_, FdarError>(with_all_classes(probs, &proper_y, n_classes))
    };
    let cal_probs = probs(&cal_data, cal_cov.as_ref())?;
    let cal_true = subset_vec_usize(&labels, &cal_idx);
    let cal_scores = compute_cal_scores(&cal_probs, &cal_true, score_type);

    // Get test probabilities
    let test_probs = probs(test_data, covariates_test)?;
    let test_pred_classes: Vec<usize> = test_probs.iter().map(|p| argmax(p)).collect();

    Ok(build_classification_result(
        cal_scores,
        &test_probs,
        test_pred_classes,
        alpha,
        ConformalMethod::Split,
        score_type,
    ))
}

/// Split-conformal prediction sets for functional logistic regression.
///
/// Refits [`functional_logistic`](crate::scalar_on_function::functional_logistic) on the proper-training subset.
/// Binary classification -> prediction sets of size 1 or 2.
///
/// The curves are assumed to be observed on a uniform grid on `[0, 1]`; use
/// [`conformal_logistic_with_argvals`] for any other grid.
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has fewer than 4 observations,
/// `test_data` is empty, `y` length differs from the number of rows in `data`,
/// `data` and `test_data` have different numbers of columns, or the scalar covariates
/// are given for only one of the two data sets, have different columns, or do not have one row
/// per curve.
/// Returns [`FdarError::InvalidParameter`] if `cal_fraction` or `alpha` is not in (0, 1),
/// the proper training set is too small for the requested `ncomp`, a value of `y` is not 0 or 1, or
/// a curve or covariate has NaN or infinite values.
/// Returns [`FdarError::ComputationFailed`] if the `functional_logistic` fitting fails.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn conformal_logistic(
    data: &FdMatrix,
    y: &[f64],
    test_data: &FdMatrix,
    scalar_train: Option<&FdMatrix>,
    scalar_test: Option<&FdMatrix>,
    ncomp: usize,
    max_iter: usize,
    tol: f64,
    score_type: ClassificationScore,
    cal_fraction: f64,
    alpha: f64,
    seed: u64,
) -> Result<ConformalClassificationResult, FdarError> {
    conformal_logistic_with_argvals(
        data,
        y,
        &unit_grid(data.ncols()),
        test_data,
        scalar_train,
        scalar_test,
        ncomp,
        max_iter,
        tol,
        score_type,
        cal_fraction,
        alpha,
        seed,
    )
}

/// [`conformal_logistic`] for curves observed on the grid `argvals`.
///
/// The refit uses [`functional_logistic_with_argvals`]; training and test curves share `argvals`.
///
/// `argvals` are the m evaluation points; the other arguments are those of [`conformal_logistic`],
/// which this function reproduces bit for bit on the uniform grid on `[0, 1]`.
///
/// # Errors
///
/// In addition to the errors of [`conformal_logistic`], returns [`FdarError::InvalidDimension`] if
/// `argvals.len() != m` and [`FdarError::InvalidParameter`] if `argvals` is not finite and
/// strictly increasing.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn conformal_logistic_with_argvals(
    data: &FdMatrix,
    y: &[f64],
    argvals: &[f64],
    test_data: &FdMatrix,
    scalar_train: Option<&FdMatrix>,
    scalar_test: Option<&FdMatrix>,
    ncomp: usize,
    max_iter: usize,
    tol: f64,
    score_type: ClassificationScore,
    cal_fraction: f64,
    alpha: f64,
    seed: u64,
) -> Result<ConformalClassificationResult, FdarError> {
    let n = data.nrows();
    validate_split_inputs(n, test_data.nrows(), cal_fraction, alpha)?;
    if y.len() != n {
        return Err(FdarError::InvalidDimension {
            parameter: "y",
            expected: format!("{n}"),
            actual: format!("{}", y.len()),
        });
    }
    if data.ncols() != test_data.ncols() {
        return Err(FdarError::InvalidDimension {
            parameter: "test_data",
            expected: format!("{} columns", data.ncols()),
            actual: format!("{} columns", test_data.ncols()),
        });
    }

    validate_argvals(argvals, data.ncols())?;
    check_scalar_covariates(scalar_train, n, scalar_test, test_data.nrows())?;
    check_finite_curves(
        (data, scalar_train, "scalar_train"),
        (test_data, scalar_test, "scalar_test"),
    )?;
    // The refit checks only the proper-training labels; -1 would count as class 0 in calibration.
    check_binary_labels(y)?;

    let (proper_idx, cal_idx) = conformal_split(n, cal_fraction, seed);
    if proper_idx.len() < ncomp + 2 {
        return Err(FdarError::InvalidParameter {
            parameter: "ncomp",
            message: format!(
                "proper training set size {} too small for ncomp={}",
                proper_idx.len(),
                ncomp
            ),
        });
    }

    let proper_data = subsample_rows(data, &proper_idx);
    let proper_y = subset_vec(y, &proper_idx);
    let proper_sc = scalar_train.map(|sc| subsample_rows(sc, &proper_idx));

    let refit = functional_logistic_with_argvals(
        &proper_data,
        &proper_y,
        argvals,
        proper_sc.as_ref(),
        ncomp,
        max_iter,
        tol,
    )?;

    // Calibration: get probabilities
    let cal_data = subsample_rows(data, &cal_idx);
    let cal_sc = scalar_train.map(|sc| subsample_rows(sc, &cal_idx));
    let cal_scores_mat = project_scores(
        &cal_data,
        &refit.fpca.mean,
        &refit.fpca.rotation,
        refit.ncomp,
        &refit.fpca.weights,
    );
    let cal_probs = logistic_probs_from_scores(&refit, &cal_scores_mat, cal_sc.as_ref());
    let cal_true: Vec<usize> = cal_idx.iter().map(|&i| y[i] as usize).collect();
    let cal_scores = compute_cal_scores(&cal_probs, &cal_true, score_type);

    // Test: get probabilities
    let test_scores_mat = project_scores(
        test_data,
        &refit.fpca.mean,
        &refit.fpca.rotation,
        refit.ncomp,
        &refit.fpca.weights,
    );
    let test_probs = logistic_probs_from_scores(&refit, &test_scores_mat, scalar_test);
    let test_pred_classes: Vec<usize> = test_probs.iter().map(|p| argmax(p)).collect();

    Ok(build_classification_result(
        cal_scores,
        &test_probs,
        test_pred_classes,
        alpha,
        ConformalMethod::Split,
        score_type,
    ))
}

/// Split-conformal prediction sets for elastic logistic regression.
///
/// Refits [`elastic_logistic`] on the proper-training subset and predicts the calibration and test curves
/// with [`try_predict_elastic_logistic`]: each gets the warp of the proper-training curve closest to
/// it, and the labels of the calibration curves are not used for the alignment. `lambda` is the penalty of
/// [`elastic_logistic`], whose documentation has the conversion from versions up to 0.51.
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has fewer than 4 observations,
/// `test_data` is empty, `y` length differs from the number of rows in `data`,
/// `data` and `test_data` have different numbers of columns, or `argvals` does not match them.
/// Returns [`FdarError::InvalidParameter`] if `cal_fraction` or `alpha` is not in (0, 1), a value of
/// `data` or `test_data` is not finite, `argvals` is not finite and strictly increasing, a label
/// is not -1 or 1, or `lambda` is negative or not finite.
/// Returns [`FdarError::ComputationFailed`] if the `elastic_logistic` fitting fails.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn conformal_elastic_logistic(
    data: &FdMatrix,
    y: &[i8],
    test_data: &FdMatrix,
    argvals: &[f64],
    lambda: f64,
    score_type: ClassificationScore,
    cal_fraction: f64,
    alpha: f64,
    seed: u64,
) -> Result<ConformalClassificationResult, FdarError> {
    let n = data.nrows();
    validate_split_inputs(n, test_data.nrows(), cal_fraction, alpha)?;
    if y.len() != n {
        return Err(FdarError::InvalidDimension {
            parameter: "y",
            expected: format!("{n}"),
            actual: format!("{}", y.len()),
        });
    }
    if data.ncols() != test_data.ncols() {
        return Err(FdarError::InvalidDimension {
            parameter: "test_data",
            expected: format!("{} columns", data.ncols()),
            actual: format!("{} columns", test_data.ncols()),
        });
    }

    super::elastic::check_elastic_input(data, test_data, argvals)?;
    check_sign_labels(y)?;

    let (proper_idx, cal_idx) = conformal_split(n, cal_fraction, seed);

    let proper_data = subsample_rows(data, &proper_idx);
    let proper_y = subset_vec_i8(y, &proper_idx);

    let refit = elastic_logistic(&proper_data, &proper_y, argvals, 20, lambda, 50, 1e-4)?;

    // Calibration probabilities
    let cal_data = subsample_rows(data, &cal_idx);
    let cal_probs = predict_elastic_logistic_probs(&refit, &cal_data, argvals)?;
    let cal_true: Vec<usize> = cal_idx.iter().map(|&i| usize::from(y[i] == 1)).collect();
    let cal_scores = compute_cal_scores(&cal_probs, &cal_true, score_type);

    // Test probabilities
    let test_probs = predict_elastic_logistic_probs(&refit, test_data, argvals)?;
    let test_pred_classes: Vec<usize> = test_probs.iter().map(|p| argmax(p)).collect();

    Ok(build_classification_result(
        cal_scores,
        &test_probs,
        test_pred_classes,
        alpha,
        ConformalMethod::Split,
        score_type,
    ))
}

// ═══════════════════════════════════════════════════════════════════════════
// Classification prediction helpers
// ═══════════════════════════════════════════════════════════════════════════

/// Class probabilities of a classifier fitted to the labels `fitted`, for all classes `0..n_classes`.
/// Classes that `fitted` does not have get probability 0.
fn with_all_classes(probs: Vec<Vec<f64>>, fitted: &[usize], n_classes: usize) -> Vec<Vec<f64>> {
    let mut present = fitted.to_vec();
    present.sort_unstable();
    present.dedup();
    if present.len() == n_classes {
        return probs;
    }
    let expand = |p: Vec<f64>| {
        let mut all = vec![0.0; n_classes];
        for (&class, &v) in present.iter().zip(&p) {
            all[class] = v;
        }
        all
    };
    probs.into_iter().map(expand).collect()
}

/// Helper: get binary class probabilities from functional logistic result.
fn logistic_probs_from_scores(
    fit: &crate::scalar_on_function::FunctionalLogisticResult,
    scores: &FdMatrix,
    scalar_covariates: Option<&FdMatrix>,
) -> Vec<Vec<f64>> {
    let n = scores.nrows();
    let ncomp = fit.ncomp;
    (0..n)
        .map(|i| {
            let s: Vec<f64> = (0..ncomp).map(|k| scores[(i, k)]).collect();
            let sc_row: Option<Vec<f64>> =
                scalar_covariates.map(|sc| (0..sc.ncols()).map(|j| sc[(i, j)]).collect());
            let mut eta = fit.coefficients[0];
            for k in 0..ncomp {
                eta += fit.coefficients[1 + k] * s[k];
            }
            if let Some(ref sc) = sc_row {
                for (j, &v) in sc.iter().enumerate() {
                    if j < fit.gamma.len() {
                        eta += fit.gamma[j] * v;
                    }
                }
            }
            let p1 = crate::scalar_on_function::sigmoid(eta);
            vec![1.0 - p1, p1]
        })
        .collect()
}

/// Helper: binary class probabilities from an elastic logistic result.
fn predict_elastic_logistic_probs(
    result: &ElasticLogisticResult,
    new_data: &FdMatrix,
    argvals: &[f64],
) -> Result<Vec<Vec<f64>>, FdarError> {
    let probabilities = try_predict_elastic_logistic(result, new_data, argvals)?;
    Ok(probabilities.iter().map(|&p| vec![1.0 - p, p]).collect())
}
