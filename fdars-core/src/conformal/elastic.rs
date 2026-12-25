//! Split-conformal prediction intervals for elastic regression models.

use crate::cv::subset_vec;
use crate::elastic_regression::{
    elastic_pcr, elastic_regression, try_predict_elastic_pcr, try_predict_elastic_regression,
    PcaMethod,
};
use crate::error::FdarError;
use crate::explain::subsample_rows;
use crate::grid::validate_argvals;
use crate::linalg::check_finite_input;
use crate::matrix::FdMatrix;

use super::{
    build_regression_result, conformal_split, validate_split_inputs, ConformalConfig,
    ConformalMethod, ConformalRegressionResult,
};

/// Require finite curves on a strictly increasing grid. The refit sees only the proper-training
/// curves, and the alignment of the others would skip NaN.
pub(super) fn check_elastic_input(
    data: &FdMatrix,
    test_data: &FdMatrix,
    argvals: &[f64],
) -> Result<(), FdarError> {
    validate_argvals(argvals, data.ncols())?;
    check_finite_input(data.as_slice(), "data")?;
    check_finite_input(test_data.as_slice(), "test_data")
}

/// Split-conformal prediction intervals for elastic regression.
///
/// Refits [`elastic_regression`] on the proper-training subset and predicts
/// the calibration and test curves with [`try_predict_elastic_regression`]: each gets the warp of the
/// proper-training curve closest to it. The responses of the calibration curves are not used for the
/// alignment, so their residuals are comparable to those of new curves.
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has fewer than 4 observations,
/// `test_data` is empty, `y` length differs from the number of rows in `data`,
/// `data` and `test_data` have different numbers of columns, or `argvals` does not match them.
/// Returns [`FdarError::InvalidParameter`] if `cal_fraction` or `alpha` is not in (0, 1), a value of
/// `data`, `y` or `test_data` is not finite, or `argvals` is not finite and strictly increasing.
/// Returns [`FdarError::ComputationFailed`] if the internal `elastic_regression` fitting fails.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn conformal_elastic_regression(
    data: &FdMatrix,
    y: &[f64],
    test_data: &FdMatrix,
    argvals: &[f64],
    ncomp_beta: usize,
    lambda: f64,
    cal_fraction: f64,
    alpha: f64,
    seed: u64,
) -> Result<ConformalRegressionResult, FdarError> {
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
    check_elastic_input(data, test_data, argvals)?;
    check_finite_input(y, "y")?;

    let (proper_idx, cal_idx) = conformal_split(n, cal_fraction, seed);

    let proper_data = subsample_rows(data, &proper_idx);
    let proper_y = subset_vec(y, &proper_idx);

    let refit = elastic_regression(
        &proper_data,
        &proper_y,
        argvals,
        ncomp_beta,
        lambda,
        20,
        1e-4,
    )?;

    // Calibration predictions
    let cal_data = subsample_rows(data, &cal_idx);
    let cal_preds = try_predict_elastic_regression(&refit, &cal_data, argvals)?;
    let cal_residuals: Vec<f64> = cal_idx
        .iter()
        .enumerate()
        .map(|(i, &orig)| (y[orig] - cal_preds[i]).abs())
        .collect();

    // Test predictions
    let test_preds = try_predict_elastic_regression(&refit, test_data, argvals)?;

    Ok(build_regression_result(
        cal_residuals,
        test_preds,
        alpha,
        ConformalMethod::Split,
    ))
}

/// Split-conformal prediction intervals for elastic PCR.
///
/// Refits [`elastic_pcr`] on the proper-training subset and predicts the calibration and test curves
/// with [`try_predict_elastic_pcr`], which aligns them as the fit aligned the proper-training curves.
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has fewer than 4 observations,
/// `test_data` is empty, `y` length differs from the number of rows in `data`,
/// `data` and `test_data` have different numbers of columns, or `argvals` does not match them.
/// Returns [`FdarError::InvalidParameter`] if `cal_fraction` or `alpha` is not in (0, 1), a value of
/// `data`, `y` or `test_data` is not finite, or `argvals` is not finite and strictly increasing.
/// Returns [`FdarError::ComputationFailed`] if `elastic_pcr` fitting or prediction fails.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn conformal_elastic_pcr(
    data: &FdMatrix,
    y: &[f64],
    test_data: &FdMatrix,
    argvals: &[f64],
    ncomp: usize,
    pca_method: PcaMethod,
    lambda: f64,
    cal_fraction: f64,
    alpha: f64,
    seed: u64,
) -> Result<ConformalRegressionResult, FdarError> {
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
    check_elastic_input(data, test_data, argvals)?;
    check_finite_input(y, "y")?;

    let (proper_idx, cal_idx) = conformal_split(n, cal_fraction, seed);

    let proper_data = subsample_rows(data, &proper_idx);
    let proper_y = subset_vec(y, &proper_idx);

    let refit = elastic_pcr(
        &proper_data,
        &proper_y,
        argvals,
        ncomp,
        pca_method,
        lambda,
        20,
        1e-4,
    )?;

    // Calibration predictions
    let cal_data = subsample_rows(data, &cal_idx);
    let cal_preds = try_predict_elastic_pcr(&refit, &cal_data, argvals)?;
    let cal_residuals: Vec<f64> = cal_idx
        .iter()
        .enumerate()
        .map(|(i, &orig)| (y[orig] - cal_preds[i]).abs())
        .collect();

    // Test predictions
    let test_preds = try_predict_elastic_pcr(&refit, test_data, argvals)?;

    Ok(build_regression_result(
        cal_residuals,
        test_preds,
        alpha,
        ConformalMethod::Split,
    ))
}

/// Split-conformal prediction intervals for elastic regression using a [`ConformalConfig`].
///
/// This is the config-based alternative to [`conformal_elastic_regression`].
///
/// # Errors
///
/// Same error conditions as [`conformal_elastic_regression`].
#[must_use = "expensive computation whose result should not be discarded"]
pub fn conformal_elastic_regression_with_config(
    data: &FdMatrix,
    y: &[f64],
    test_data: &FdMatrix,
    argvals: &[f64],
    ncomp_beta: usize,
    lambda: f64,
    config: &ConformalConfig,
) -> Result<ConformalRegressionResult, FdarError> {
    conformal_elastic_regression(
        data,
        y,
        test_data,
        argvals,
        ncomp_beta,
        lambda,
        config.cal_fraction,
        config.alpha,
        config.seed,
    )
}

/// Split-conformal prediction intervals for elastic PCR using a [`ConformalConfig`].
///
/// This is the config-based alternative to [`conformal_elastic_pcr`].
///
/// # Errors
///
/// Same error conditions as [`conformal_elastic_pcr`].
#[must_use = "expensive computation whose result should not be discarded"]
pub fn conformal_elastic_pcr_with_config(
    data: &FdMatrix,
    y: &[f64],
    test_data: &FdMatrix,
    argvals: &[f64],
    ncomp: usize,
    pca_method: PcaMethod,
    lambda: f64,
    config: &ConformalConfig,
) -> Result<ConformalRegressionResult, FdarError> {
    conformal_elastic_pcr(
        data,
        y,
        test_data,
        argvals,
        ncomp,
        pca_method,
        lambda,
        config.cal_fraction,
        config.alpha,
        config.seed,
    )
}
