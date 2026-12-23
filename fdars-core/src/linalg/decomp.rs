//! Verified SVD and symmetric eigendecomposition (GH #120).
//!
//! nalgebra 0.33 finishes both iterations with 2×2 problems that it solves with
//! cancellation. In the SVD, a component of the left vector is `(m11·c + m12·s) / v1`, where
//! the numerator nearly vanishes and `v1` is the smaller singular value; for (nearly)
//! singular matrices the result can be off by the size of the matrix, without an error. In
//! the eigendecomposition it is `λ − d` for a small off-diagonal entry; the errors seen there
//! are smaller, up to about 1e-2 of the matrix.
//!
//! Every result is therefore checked against the matrix, and only one that fails is replaced
//! by a decomposition computed here: column-pivoted QR and one-sided Jacobi for the SVD,
//! tridiagonal QL for the symmetric eigenproblem. Results that pass are returned unchanged,
//! bit for bit.

use nalgebra::linalg::SymmetricTridiagonal;
use nalgebra::{DMatrix, DVector, Dyn, SymmetricEigen, SVD};

/// Largest accepted `‖A − U S Vᵀ‖ / ‖A‖` and `‖QᵀQ − I‖` (Frobenius) for a matrix whose
/// larger dimension is `dim`.
fn tolerance(dim: usize) -> f64 {
    16.0 * f64::EPSILON * dim.max(16) as f64
}

/// Iteration limit for nalgebra, which needs about two iterations per singular value.
fn iteration_limit(dim: usize) -> usize {
    1000 + 100 * dim
}

/// Number of probe vectors. An error `E` is missed if all `‖E x‖` are far below `‖E‖`; with
/// four vectors the chance for a factor of 100 is about 1e-8.
const PROBES: usize = 4;

/// `n × PROBES` pseudo-random matrix, entries uniform with mean 0 and variance 1. Fixed for
/// a given `n`, so that results are reproducible.
fn probes(n: usize) -> DMatrix<f64> {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    DMatrix::from_fn(n, PROBES, |_, _| {
        // Knuth's MMIX generator; the high bits are the good ones.
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let unit = (state >> 11) as f64 / (1_u64 << 53) as f64;
        (2.0 * unit - 1.0) * 3.0_f64.sqrt()
    })
}

/// Estimate of `‖A − L diag(d) R‖ ≤ tol ‖A‖` (Frobenius) from products with a few vectors,
/// for `scaled` = A / `scale`. Costs O(PROBES · size) rather than a matrix product.
fn reconstructs(
    scaled: &DMatrix<f64>,
    scale: f64,
    left: &DMatrix<f64>,
    values: &DVector<f64>,
    right: &DMatrix<f64>,
    tol: f64,
) -> bool {
    let x = probes(scaled.ncols());
    let mut coef = right * &x;
    for mut col in coef.column_iter_mut() {
        for (c, &v) in col.iter_mut().zip(values.iter()) {
            *c *= v / scale;
        }
    }
    let residual = scaled * x - left * coef;
    // False for NaN.
    residual.norm() <= tol * scaled.norm() * (PROBES as f64).sqrt()
}

/// Estimate of `‖Q Qᵀ − I‖ ≤ tol` (Frobenius) for a matrix with orthonormal rows.
fn has_orthonormal_rows(q: &DMatrix<f64>, tol: f64) -> bool {
    let x = probes(q.nrows());
    let residual = q * q.tr_mul(&x) - x;
    residual.norm() <= tol * (PROBES as f64).sqrt()
}

/// Same for orthonormal columns.
fn has_orthonormal_columns(q: &DMatrix<f64>, tol: f64) -> bool {
    let x = probes(q.ncols());
    let residual = q.tr_mul(&(q * &x)) - x;
    residual.norm() <= tol * (PROBES as f64).sqrt()
}

fn svd_is_accurate(scaled: &DMatrix<f64>, scale: f64, svd: &SVD<f64, Dyn, Dyn>) -> bool {
    let (Some(u), Some(v_t)) = (svd.u.as_ref(), svd.v_t.as_ref()) else {
        return false;
    };
    let tol = tolerance(scaled.nrows().max(scaled.ncols()));
    reconstructs(scaled, scale, u, &svd.singular_values, v_t, tol)
        && has_orthonormal_columns(u, tol)
        && has_orthonormal_rows(v_t, tol)
}

/// Thin SVD of a finite, non-empty matrix with nalgebra's (unsorted) order of the singular
/// values; `None` if no accurate decomposition was found.
pub(super) fn verified_svd(mat: DMatrix<f64>) -> Option<SVD<f64, Dyn, Dyn>> {
    let scale = mat.amax();
    let dim = mat.nrows().min(mat.ncols());
    if scale == 0.0 {
        return Some(SVD::new_unordered(mat, true, true));
    }
    let scaled = mat.map(|v| v / scale);
    // Same tolerance as `SVD::new`, which has no iteration limit.
    let eps = 5.0 * f64::EPSILON;
    SVD::try_new_unordered(mat, true, true, eps, iteration_limit(dim))
        .filter(|svd| svd_is_accurate(&scaled, scale, svd))
        .or_else(|| {
            let mut svd = jacobi_svd(&scaled);
            svd.singular_values *= scale;
            Some(svd).filter(|svd| svd_is_accurate(&scaled, scale, svd))
        })
}

/// Eigendecomposition of a finite symmetric matrix (the lower triangle is read);
/// `None` if no accurate decomposition was found.
pub(super) fn verified_symmetric_eigen(
    mat: DMatrix<f64>,
    eps: f64,
) -> Option<SymmetricEigen<f64, Dyn>> {
    let scale = mat.amax();
    let n = mat.nrows();
    if scale == 0.0 {
        return Some(SymmetricEigen::new(mat));
    }
    let mut scaled = mat.map(|v| v / scale);
    scaled.fill_upper_triangle_with_lower_triangle();
    let accurate = |eig: &SymmetricEigen<f64, Dyn>| {
        let (q, tol) = (&eig.eigenvectors, tolerance(n));
        reconstructs(&scaled, scale, q, &eig.eigenvalues, &q.transpose(), tol)
            && has_orthonormal_columns(q, tol)
    };
    SymmetricEigen::try_new(mat, eps, iteration_limit(n))
        .filter(accurate)
        .or_else(|| {
            let mut eig = ql_symmetric_eigen(scaled.clone())?;
            eig.eigenvalues *= scale;
            Some(eig).filter(accurate)
        })
}

// ---------------------------------------------------------------------------
// SVD: column-pivoted QR, then one-sided Jacobi
// ---------------------------------------------------------------------------

/// Thin SVD, singular values unsorted. Entries of `a` are at most 1 in absolute value.
///
/// `A P = Q R`, and one-sided Jacobi on the rows of `R` gives `(R Pᵀ)ᵀ W = V S`, so
/// `A = (Q W) S Vᵀ`. Rows of `R` at rounding level are left out of the Jacobi step: their
/// norms are the remaining singular values (noise, as from any other algorithm), their left
/// vectors are the remaining columns of `Q`, and their right vectors complete `V`.
fn jacobi_svd(a: &DMatrix<f64>) -> SVD<f64, Dyn, Dyn> {
    if a.nrows() < a.ncols() {
        let svd = jacobi_svd(&a.transpose());
        return SVD {
            u: svd.v_t.map(|v_t| v_t.transpose()),
            v_t: svd.u.map(|u| u.transpose()),
            singular_values: svd.singular_values,
        };
    }
    let k = a.ncols();
    let qr = a.clone().col_piv_qr();
    let mut r_mat = qr.r();
    let rank = numerical_rank(&r_mat);
    let row_norms = DVector::from_iterator(k, r_mat.row_iter().map(|row| row.norm()));
    qr.p().inv_permute_columns(&mut r_mat);

    let mut vs = r_mat.rows(0, rank).transpose();
    let mut w = DMatrix::<f64>::identity(rank, rank);
    orthogonalize_columns(&mut vs, &mut w);

    let norms: Vec<f64> = vs.column_iter().map(|c| c.norm()).collect();
    let mut order: Vec<usize> = (0..rank).collect();
    order.sort_by(|&i, &j| norms[j].total_cmp(&norms[i]));

    let mut u = qr.q();
    let rotated = u.columns(0, rank) * w;
    let mut singular_values = row_norms;
    let mut v = DMatrix::zeros(k, k);
    for (new, &old) in order.iter().enumerate() {
        singular_values[new] = norms[old];
        u.set_column(new, &rotated.column(old));
        if norms[old] > 0.0 {
            v.set_column(new, &(vs.column(old) / norms[old]));
        }
    }
    let nonzero = order.iter().filter(|&&i| norms[i] > 0.0).count();
    complete_basis(&mut v, nonzero);
    SVD {
        u: Some(u),
        v_t: Some(v.transpose()),
        singular_values,
    }
}

/// Number of rows of a pivoted `R` to keep so that the rest is below rounding level.
fn numerical_rank(r: &DMatrix<f64>) -> usize {
    let cutoff = (2.0 * f64::EPSILON * r.norm()).powi(2);
    let mut rest = 0.0;
    let mut rank = r.nrows();
    while rank > 0 {
        rest += r.row(rank - 1).norm_squared();
        if rest > cutoff {
            break;
        }
        rank -= 1;
    }
    rank
}

/// One-sided Jacobi: rotate the columns of `a` until they are orthogonal, and apply the
/// same rotations to the columns of `w`.
fn orthogonalize_columns(a: &mut DMatrix<f64>, w: &mut DMatrix<f64>) {
    const MAX_SWEEPS: usize = 60;
    let (rows, cols) = a.shape();
    let tol = f64::EPSILON * (rows as f64).sqrt();
    for _ in 0..MAX_SWEEPS {
        let mut rotated = false;
        for p in 0..cols {
            for q in (p + 1)..cols {
                let (x, y) = column_pair(a, p, q);
                if let Some((c, s)) = jacobi_rotation(x, y, tol) {
                    rotate(x, y, c, s);
                    let (x, y) = column_pair(w, p, q);
                    rotate(x, y, c, s);
                    rotated = true;
                }
            }
        }
        if !rotated {
            return;
        }
    }
}

/// Columns `p < q` of `a`.
fn column_pair(a: &mut DMatrix<f64>, p: usize, q: usize) -> (&mut [f64], &mut [f64]) {
    let n = a.nrows();
    let (left, right) = a.as_mut_slice().split_at_mut(q * n);
    (&mut left[p * n..(p + 1) * n], &mut right[..n])
}

/// Rotation that makes `x` and `y` orthogonal; `None` if they already are.
fn jacobi_rotation(x: &[f64], y: &[f64], tol: f64) -> Option<(f64, f64)> {
    let (mut xx, mut yy, mut xy) = (0.0, 0.0, 0.0);
    for (&a, &b) in x.iter().zip(y) {
        xx += a * a;
        yy += b * b;
        xy += a * b;
    }
    if xy.abs() <= tol * xx.sqrt() * yy.sqrt() {
        return None;
    }
    let zeta = (yy - xx) / (2.0 * xy);
    let t = zeta.signum() / (zeta.abs() + zeta.hypot(1.0));
    let c = 1.0 / t.hypot(1.0);
    Some((c, c * t))
}

/// `(x, y) <- (c x - s y, s x + c y)`
fn rotate(x: &mut [f64], y: &mut [f64], c: f64, s: f64) {
    for (a, b) in x.iter_mut().zip(y) {
        (*a, *b) = (c * *a - s * *b, s * *a + c * *b);
    }
}

/// Replace the columns of the square matrix `v` from `filled` on, which are zero, such that
/// all columns are orthonormal. The first `filled` columns must be.
fn complete_basis(v: &mut DMatrix<f64>, filled: usize) {
    let k = v.ncols();
    if filled < k {
        let q = v.clone().qr().q();
        v.columns_mut(filled, k - filled)
            .copy_from(&q.columns(filled, k - filled));
    }
}

// ---------------------------------------------------------------------------
// Symmetric eigenproblem: Householder tridiagonalization, then implicit QL
// ---------------------------------------------------------------------------

/// Eigendecomposition, eigenvalues descending; `None` if QL does not converge.
fn ql_symmetric_eigen(a: DMatrix<f64>) -> Option<SymmetricEigen<f64, Dyn>> {
    let n = a.nrows();
    let (mut q, diagonal, off_diagonal) = SymmetricTridiagonal::new(a).unpack();
    let mut d: Vec<f64> = diagonal.iter().copied().collect();
    let mut e: Vec<f64> = off_diagonal.iter().copied().chain([0.0]).collect();
    implicit_ql(&mut d, &mut e, &mut q)?;

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| d[j].total_cmp(&d[i]));
    Some(SymmetricEigen {
        eigenvalues: DVector::from_iterator(n, order.iter().map(|&i| d[i])),
        eigenvectors: q.select_columns(&order),
    })
}

/// Implicit QL with Wilkinson shifts (EISPACK `tql2`) for the tridiagonal matrix with
/// diagonal `d` and off-diagonal `e` (`e[n - 1] = 0`); the rotations are applied to `z`.
fn implicit_ql(d: &mut [f64], e: &mut [f64], z: &mut DMatrix<f64>) -> Option<()> {
    const MAX_ITER: usize = 100;
    let n = d.len();
    let norm = d
        .iter()
        .chain(e.iter())
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    let negligible = 0.5 * f64::EPSILON * norm;
    for l in 0..n {
        for iter in 0.. {
            let m = (l..n - 1)
                .find(|&m| e[m].abs() <= negligible)
                .unwrap_or(n - 1);
            if m == l {
                break;
            }
            if iter == MAX_ITER {
                return None;
            }
            ql_step(d, e, z, l, m);
        }
    }
    Some(())
}

/// One QL sweep on the unreduced block `l..=m`.
fn ql_step(d: &mut [f64], e: &mut [f64], z: &mut DMatrix<f64>, l: usize, m: usize) {
    let g0 = (d[l + 1] - d[l]) / (2.0 * e[l]);
    let mut g = d[m] - d[l] + e[l] / (g0 + g0.hypot(1.0).copysign(g0));
    let (mut s, mut c, mut p) = (1.0, 1.0, 0.0);
    for i in (l..m).rev() {
        let f = s * e[i];
        let b = c * e[i];
        let r = f.hypot(g);
        e[i + 1] = r;
        if r == 0.0 {
            // The block has split.
            d[i + 1] -= p;
            e[m] = 0.0;
            return;
        }
        s = f / r;
        c = g / r;
        g = d[i + 1] - p;
        let t = (d[i] - g) * s + 2.0 * c * b;
        p = s * t;
        d[i + 1] = g + p;
        g = c * t - b;
        let (x, y) = column_pair(z, i, i + 1);
        rotate(x, y, c, s);
    }
    d[l] -= p;
    e[l] = g;
    e[m] = 0.0;
}

#[cfg(test)]
mod tests;
