//! Shared linear algebra helpers: Cholesky, forward/backward substitution, OLS utilities,
//! Mahalanobis distance.

use crate::error::FdarError;
use crate::matrix::FdMatrix;
use nalgebra::{DMatrix, Dyn, SymmetricEigen, SVD};

mod decomp;

/// Fail with [`FdarError::ComputationFailed`] if the `nrows`-row column-major
/// matrix `values` has a NaN or infinite entry.
///
/// Every SVD / symmetric eigendecomposition of the crate goes through this check
/// (GH #115). A NaN makes nalgebra's SVD iterate forever (or panic while sorting the
/// singular values) and its symmetric eigendecomposition return NaN. The matrix is checked rather than
/// the caller's input because finite input can also turn non-finite on the way
/// (overflow, square roots of negative quadrature weights on a decreasing grid).
/// A finite matrix is safe: both routines first divide by the largest entry.
pub(crate) fn check_finite(
    values: &[f64],
    nrows: usize,
    operation: &'static str,
) -> Result<(), FdarError> {
    match values.iter().position(|v| !v.is_finite()) {
        None => Ok(()),
        Some(i) => Err(FdarError::ComputationFailed {
            operation,
            detail: format!(
                "non-finite value {} at row {}, column {} of the matrix to decompose; \
                 check the data, evaluation grid and parameters for NaN or infinite values",
                values[i],
                i % nrows,
                i / nrows
            ),
        }),
    }
}

/// Fail with [`FdarError::InvalidParameter`] if an input has NaN or infinite values.
///
/// For inputs whose non-finite values an intermediate step would hide from
/// [`check_finite`] (e.g. `NaN.max(0.0) == 0.0`), giving a plausible but wrong result.
pub(crate) fn check_finite_input(values: &[f64], parameter: &'static str) -> Result<(), FdarError> {
    match values.iter().position(|v| !v.is_finite()) {
        None => Ok(()),
        Some(i) => Err(FdarError::InvalidParameter {
            parameter,
            message: format!(
                "must be finite, got {} at (column-major) index {i}",
                values[i]
            ),
        }),
    }
}

/// Reject NaN and infinite values in the data of a scalar-on-function model.
/// Resampling callers check up front: they skip failed refits, so a bad curve would
/// otherwise silently drop the replicates or folds that contain it.
pub(crate) fn check_finite_regression(
    data: &FdMatrix,
    y: &[f64],
    scalar_covariates: Option<&FdMatrix>,
) -> Result<(), FdarError> {
    check_finite_input(data.as_slice(), "data")?;
    check_finite_input(y, "y")?;
    match scalar_covariates {
        Some(z) => check_finite_input(z.as_slice(), "scalar_covariates"),
        None => Ok(()),
    }
}

fn inaccurate(operation: &'static str) -> FdarError {
    FdarError::ComputationFailed {
        operation,
        detail: "the matrix decomposition did not reach the required accuracy; \
                 check the data for extreme differences in scale"
            .to_string(),
    }
}

/// Thin SVD with singular values in descending order. Every SVD of the crate goes through
/// this function or [`svd_unordered_checked`].
///
/// Fails for matrices with NaN or infinite entries (see [`check_finite`]). The result of
/// nalgebra is verified and returned bit-identical to `SVD::new(mat, compute_u, compute_v)`
/// if accurate; for (nearly) rank-deficient matrices, where it can be wrong, it is replaced
/// (GH #120, see [`decomp`]). All singular vectors are orthonormal, including those of the
/// null space.
pub(crate) fn svd_checked(
    mat: DMatrix<f64>,
    compute_u: bool,
    compute_v: bool,
    operation: &'static str,
) -> Result<SVD<f64, Dyn, Dyn>, FdarError> {
    let mut svd = svd_unordered_checked(mat, operation)?;
    svd.sort_by_singular_values();
    // Both sides are needed for the verification.
    svd.u = svd.u.filter(|_| compute_u);
    svd.v_t = svd.v_t.filter(|_| compute_v);
    Ok(svd)
}

/// [`svd_checked`] with both sides and the singular values in the order of
/// `SVD::new_unordered`, which nalgebra's `pseudo_inverse` uses.
pub(crate) fn svd_unordered_checked(
    mat: DMatrix<f64>,
    operation: &'static str,
) -> Result<SVD<f64, Dyn, Dyn>, FdarError> {
    check_finite(mat.as_slice(), mat.nrows(), operation)?;
    decomp::verified_svd(mat).ok_or_else(|| inaccurate(operation))
}

/// Eigendecomposition of a symmetric matrix (only the lower triangle is read), eigenvalues
/// in no particular order. Same guarantees as [`svd_checked`]: bit-identical to
/// `SymmetricEigen::new(mat)` where that is accurate.
pub(crate) fn symmetric_eigen_checked(
    mat: DMatrix<f64>,
    operation: &'static str,
) -> Result<SymmetricEigen<f64, Dyn>, FdarError> {
    symmetric_eigen_checked_eps(mat, f64::EPSILON, operation)
}

/// [`symmetric_eigen_checked`] with nalgebra's convergence tolerance `eps`.
pub(crate) fn symmetric_eigen_checked_eps(
    mat: DMatrix<f64>,
    eps: f64,
    operation: &'static str,
) -> Result<SymmetricEigen<f64, Dyn>, FdarError> {
    check_finite(mat.as_slice(), mat.nrows(), operation)?;
    decomp::verified_symmetric_eigen(mat, eps).ok_or_else(|| inaccurate(operation))
}

/// Cholesky factorization of a d×d row-major symmetric positive-definite matrix.
///
/// Returns the lower-triangular factor L such that `mat = L * L^T`,
/// stored as a d×d flat row-major array.
///
/// # Errors
///
/// Returns [`FdarError::ComputationFailed`] if the matrix is not positive-definite
/// (non-positive diagonal encountered during factorization).
pub(crate) fn cholesky_d(mat: &[f64], d: usize) -> Result<Vec<f64>, FdarError> {
    let mut l = vec![0.0; d * d];
    for j in 0..d {
        let mut sum = 0.0;
        for k in 0..j {
            sum += l[j * d + k] * l[j * d + k];
        }
        let diag = mat[j * d + j] - sum;
        if diag.is_nan() {
            return Err(FdarError::ComputationFailed {
                operation: "cholesky_d",
                detail: format!(
                    "NaN on the diagonal at index {j}; the matrix has NaN or infinite values"
                ),
            });
        }
        if diag <= 0.0 {
            return Err(FdarError::ComputationFailed {
                operation: "cholesky_d",
                detail: format!("non-positive diagonal at index {j}; matrix may not be positive-definite — check for collinear inputs or add regularization"),
            });
        }
        l[j * d + j] = diag.sqrt();
        for i in (j + 1)..d {
            let mut s = 0.0;
            for k in 0..j {
                s += l[i * d + k] * l[j * d + k];
            }
            l[i * d + j] = (mat[i * d + j] - s) / l[j * d + j];
        }
    }
    Ok(l)
}

/// Forward substitution: solve `L * x = b` where L is d×d lower-triangular (row-major).
pub(crate) fn forward_solve(l: &[f64], b: &[f64], d: usize) -> Vec<f64> {
    let mut x = vec![0.0; d];
    for i in 0..d {
        let mut s = 0.0;
        for j in 0..i {
            s += l[i * d + j] * x[j];
        }
        x[i] = (b[i] - s) / l[i * d + i];
    }
    x
}

/// Mahalanobis distance squared: `(x - mu)^T Sigma^{-1} (x - mu)` via Cholesky factor L.
pub(crate) fn mahalanobis_sq(x: &[f64], mu: &[f64], chol: &[f64], d: usize) -> f64 {
    let diff: Vec<f64> = x.iter().zip(mu.iter()).map(|(&a, &b)| a - b).collect();
    let y = forward_solve(chol, &diff, d);
    y.iter().map(|&v| v * v).sum()
}

/// Log-determinant from Cholesky factor L: `2 * sum(ln(L_ii))`.
pub(crate) fn log_det_from_cholesky(l: &[f64], d: usize) -> f64 {
    let mut s = 0.0;
    for i in 0..d {
        s += l[i * d + i].ln();
    }
    2.0 * s
}

/// Relative size of what rounding leaves in a computation with matrices of dimension `dim`.
pub(crate) fn rounding_level(dim: usize) -> f64 {
    16.0 * f64::EPSILON * dim.max(16) as f64
}

pub(crate) fn sum_of_squares(values: &[f64]) -> f64 {
    values.iter().map(|v| v * v).sum()
}

/// Whether values with this sum of squares around the mean differ by more than rounding errors, given
/// their raw sum of squares.
pub(crate) fn varies(centered: f64, raw: f64) -> bool {
    centered > 1e-24 * raw
}

/// Whether values with this sum of squares around the mean are equal up to rounding errors, given their
/// raw sum of squares. False for NaN and for sums that overflow, which stay visible in the result.
pub(crate) fn is_constant(centered: f64, raw: f64) -> bool {
    centered == 0.0 || (raw.is_finite() && centered <= 1e-24 * raw)
}

/// Like [`r_squared_or_zero`], but NaN and sums that overflow are not taken for those of constant values.
pub(crate) fn r_squared_unless_constant(ss_res: f64, ss_tot: f64, raw: f64) -> f64 {
    if is_constant(ss_tot, raw) {
        0.0
    } else {
        1.0 - ss_res / ss_tot
    }
}

/// `1 - ss_res / ss_tot`, or 0 if the values, with raw sum of squares `raw`, are constant up to rounding.
pub(crate) fn r_squared_or_zero(ss_res: f64, ss_tot: f64, raw: f64) -> f64 {
    if varies(ss_tot, raw) {
        1.0 - ss_res / ss_tot
    } else {
        0.0
    }
}

/// Factor for a ridge meant for columns with a mean square around 1: the mean square itself if it is
/// so small (below 0.01) that the ridge would dominate, otherwise 1.
///
/// A ridge that is too small for large columns does no harm, because [`cholesky_factor`] detects
/// singular matrices relative to their size.
pub(crate) fn small_unit(mean_square: f64) -> f64 {
    if mean_square > 0.0 && mean_square < 0.01 {
        mean_square
    } else {
        1.0
    }
}

/// Add `ridge` to the diagonal of `a = X'X` (p × p) with `n` rows of `X`, times [`small_unit`] of each
/// column, for columns with units of their own.
pub(crate) fn add_ridge(a: &mut [f64], p: usize, n: usize, ridge: f64) {
    for j in 0..p {
        let diag = &mut a[j * p + j];
        *diag += ridge * small_unit(*diag / n as f64);
    }
}

/// [`add_ridge`] for columns with the same units: [`small_unit`] is that of the largest column, so that
/// the ridge also stabilises columns that are 0 up to rounding.
pub(crate) fn add_common_ridge(a: &mut [f64], p: usize, n: usize, ridge: f64) {
    let largest = (0..p).map(|j| a[j * p + j]).fold(0.0, f64::max);
    let ridge = ridge * small_unit(largest / n as f64);
    for j in 0..p {
        a[j * p + j] += ridge;
    }
}

// ---------------------------------------------------------------------------
// Unified Cholesky / OLS helpers (consolidation of duplicated code from
// scalar_on_function, function_on_scalar, function_on_scalar_2d, famm)
// ---------------------------------------------------------------------------

/// Cholesky factorization: A = LL'.
///
/// Input: flat row-major p-by-p symmetric positive-definite matrix.
/// Returns the lower-triangular factor L (p-by-p flat row-major).
///
/// # Errors
///
/// Returns [`FdarError::ComputationFailed`] if the matrix is singular or
/// near-singular: a pivot, the part of a diagonal element left after elimination of the columns before
/// it, is at most 1e-12 of that element. For `A = X'X` this is one minus the R² of a column on those
/// before it, so that the units of the columns do not matter (GH #152).
pub(crate) fn cholesky_factor(a: &[f64], p: usize) -> Result<Vec<f64>, FdarError> {
    let mut l = vec![0.0; p * p];
    for j in 0..p {
        let mut diag = a[j * p + j];
        for k in 0..j {
            diag -= l[j * p + k] * l[j * p + k];
        }
        if diag <= 1e-12 * a[j * p + j] {
            return Err(FdarError::ComputationFailed {
                operation: "Cholesky factorization",
                detail: "matrix is singular or near-singular; try reducing ncomp or check for collinear FPC scores".into(),
            });
        }
        l[j * p + j] = diag.sqrt();
        for i in (j + 1)..p {
            let mut s = a[i * p + j];
            for k in 0..j {
                s -= l[i * p + k] * l[j * p + k];
            }
            l[i * p + j] = s / l[j * p + j];
        }
    }
    Ok(l)
}

/// Solve Lz = b (forward substitution) then L'x = z (backward substitution).
///
/// L is a p-by-p lower-triangular matrix stored flat row-major.
pub(crate) fn cholesky_forward_back(l: &[f64], b: &[f64], p: usize) -> Vec<f64> {
    let mut z = b.to_vec();
    for j in 0..p {
        for k in 0..j {
            z[j] -= l[j * p + k] * z[k];
        }
        z[j] /= l[j * p + j];
    }
    for j in (0..p).rev() {
        for k in (j + 1)..p {
            z[j] -= l[k * p + j] * z[k];
        }
        z[j] /= l[j * p + j];
    }
    z
}

/// Solve Ax = b via Cholesky decomposition (A must be symmetric positive definite).
pub(crate) fn cholesky_solve(a: &[f64], b: &[f64], p: usize) -> Result<Vec<f64>, FdarError> {
    let l = cholesky_factor(a, p)?;
    Ok(cholesky_forward_back(&l, b, p))
}

/// Compute X'X (symmetric, p-by-p stored flat row-major).
pub(crate) fn compute_xtx(x: &FdMatrix) -> Vec<f64> {
    let (n, p) = x.shape();
    let mut xtx = vec![0.0; p * p];
    for k in 0..p {
        for j in k..p {
            let mut s = 0.0;
            for i in 0..n {
                s += x[(i, k)] * x[(i, j)];
            }
            xtx[k * p + j] = s;
            xtx[j * p + k] = s;
        }
    }
    xtx
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::lcg_values;

    fn bits(xs: &[f64]) -> Vec<u64> {
        xs.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn cholesky_d_rejects_nan() {
        let valid = [4.0, 2.0, 2.0, 5.0];
        assert_eq!(cholesky_d(&valid, 2).unwrap(), [2.0, 0.0, 1.0, 2.0]);
        // The upper triangle is not read.
        for k in [0, 2, 3] {
            let mut mat = valid;
            mat[k] = f64::NAN;
            assert!(cholesky_d(&mat, 2).is_err(), "NaN at {k}");
        }
    }

    #[test]
    fn checked_decompositions_are_bit_identical_on_finite_input() {
        // Includes entries near the overflow and underflow limits.
        for scale in [1.0, 1e300, 1e-300] {
            let values: Vec<f64> = lcg_values(7 * 5, 3).iter().map(|v| v * scale).collect();
            let mat = DMatrix::from_column_slice(7, 5, &values);
            let a = svd_checked(mat.clone(), true, true, "test").unwrap();
            let b = SVD::new(mat.clone(), true, true);
            assert_eq!(
                bits(a.singular_values.as_slice()),
                bits(b.singular_values.as_slice())
            );
            assert_eq!(bits(a.u.unwrap().as_slice()), bits(b.u.unwrap().as_slice()));
            assert_eq!(
                bits(a.v_t.unwrap().as_slice()),
                bits(b.v_t.unwrap().as_slice())
            );

            let sq = mat.rows(0, 5).into_owned();
            let sym = &sq + sq.transpose();
            let a = symmetric_eigen_checked(sym.clone(), "test").unwrap();
            let b = SymmetricEigen::new(sym);
            assert_eq!(
                bits(a.eigenvalues.as_slice()),
                bits(b.eigenvalues.as_slice())
            );
            assert_eq!(
                bits(a.eigenvectors.as_slice()),
                bits(b.eigenvectors.as_slice())
            );
        }
    }

    #[test]
    fn checked_decompositions_reject_nonfinite_entries() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut mat = DMatrix::from_column_slice(4, 4, &lcg_values(16, 5));
            mat[(2, 3)] = bad;
            let err = svd_checked(mat.clone(), true, true, "test").unwrap_err();
            assert!(err.to_string().contains("row 2, column 3"), "{err}");
            assert!(symmetric_eigen_checked(mat, "test").is_err());
        }
    }

    /// The ridge is added in units of the mean square, but only if that is below 0.01.
    #[test]
    fn ridge_in_units_of_the_data() {
        for (mean_square, unit) in [
            (0.005, 0.005),
            (0.01, 1.0),
            (3.0, 1.0),
            (0.0, 1.0),
            (-0.005, 1.0),
        ] {
            assert_eq!(small_unit(mean_square), unit);
        }
        // n = 4: mean squares 0.005 and 2
        let a = [0.02, 0.7, 0.7, 8.0];
        let mut own = a;
        add_ridge(&mut own, 2, 4, 0.5);
        assert_eq!(own, [0.02 + 0.5 * 0.005, 0.7, 0.7, 8.5]);
        let mut common = a;
        add_common_ridge(&mut common, 2, 4, 0.5);
        assert_eq!(common, [0.52, 0.7, 0.7, 8.5]);
        let mut small = [0.004, 0.001, 0.001, 0.02];
        add_common_ridge(&mut small, 2, 4, 0.5);
        assert_eq!(small, [0.004 + 0.0025, 0.001, 0.001, 0.02 + 0.0025]);
    }
}
