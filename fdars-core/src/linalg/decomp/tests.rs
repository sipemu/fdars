use super::*;
use crate::test_helpers::lcg_values;

fn random(rows: usize, cols: usize, seed: u64) -> DMatrix<f64> {
    DMatrix::from_column_slice(rows, cols, &lcg_values(rows * cols, seed))
}

fn defect(q: &DMatrix<f64>) -> f64 {
    (q.tr_mul(q) - DMatrix::identity(q.ncols(), q.ncols())).norm()
}

/// Eigenvalues (descending) by the classical two-sided Jacobi method, which shares no code
/// with nalgebra or the fallbacks.
fn reference_eigenvalues(mut a: DMatrix<f64>) -> Vec<f64> {
    let n = a.nrows();
    let norm = a.norm();
    for _ in 0..50 {
        let off: f64 = (0..n)
            .flat_map(|j| (0..j).map(move |i| (i, j)))
            .map(|ij| a[ij] * a[ij])
            .sum();
        if off.sqrt() <= 1e-16 * norm {
            break;
        }
        for q in 1..n {
            for p in 0..q {
                reference_rotation(&mut a, p, q);
            }
        }
    }
    let mut values: Vec<f64> = a.diagonal().iter().copied().collect();
    values.sort_by(|x, y| y.total_cmp(x));
    values
}

fn reference_rotation(a: &mut DMatrix<f64>, p: usize, q: usize) {
    if a[(p, q)] == 0.0 {
        return;
    }
    let angle = 0.5 * (2.0 * a[(p, q)]).atan2(a[(q, q)] - a[(p, p)]);
    let (s, c) = angle.sin_cos();
    for k in 0..a.nrows() {
        let (x, y) = (a[(k, p)], a[(k, q)]);
        a[(k, p)] = c * x - s * y;
        a[(k, q)] = s * x + c * y;
    }
    for k in 0..a.nrows() {
        let (x, y) = (a[(p, k)], a[(q, k)]);
        a[(p, k)] = c * x - s * y;
        a[(q, k)] = s * x + c * y;
    }
}

/// Singular values as the largest eigenvalues of `[0 A; Aᵀ 0]`, which does not square `A`.
fn reference_singular_values(a: &DMatrix<f64>) -> Vec<f64> {
    let (n, m) = a.shape();
    let mut block = DMatrix::zeros(n + m, n + m);
    block.view_mut((0, n), (n, m)).copy_from(a);
    block.view_mut((n, 0), (m, n)).copy_from(&a.transpose());
    let mut values = reference_eigenvalues(block);
    values.truncate(n.min(m));
    values
}

/// Matrices over shape and rank: products, duplicated rows, duplicated columns, column-centred
/// cosine curves (GH #120) and a decaying spectrum. Largest entry 1.
fn cases() -> Vec<(String, DMatrix<f64>)> {
    let shapes = [(1, 1), (1, 6), (6, 1), (2, 2), (5, 5), (6, 4), (4, 9)];
    let large = [(12, 12), (21, 20), (20, 21), (26, 9), (9, 26)];
    let mut out = Vec::new();
    for (n, m) in shapes.into_iter().chain(large) {
        let k = n.min(m);
        for rank in [1, 2, 3, k / 2, k - 1, k] {
            if rank == 0 || rank > k {
                continue;
            }
            for (kind, a) in matrices(n, m, rank) {
                let a = &a / a.amax().max(f64::MIN_POSITIVE);
                out.push((format!("{kind} {n}x{m} rank {rank}"), a));
            }
        }
    }
    out
}

fn matrices(n: usize, m: usize, rank: usize) -> [(&'static str, DMatrix<f64>); 5] {
    let seed = (100 * n + 10 * m + rank) as u64;
    let full = random(n, m, seed);
    let (left, right) = (random(n, rank, seed + 1), random(rank, m, seed + 2));
    let cosine = |k: usize, j: usize| {
        ((k + 1) as f64 * std::f64::consts::PI * j as f64 / m.max(2) as f64).cos()
    };
    let mut curves = &left * DMatrix::from_fn(rank, m, cosine);
    for mut col in curves.column_iter_mut() {
        let mean = col.mean();
        col.add_scalar_mut(-mean);
    }
    let decay = DMatrix::from_fn(rank, m, |i, j| right[(i, j)] * 0.01_f64.powi(i as i32));
    [
        ("product", &left * &right),
        (
            "duplicated rows",
            DMatrix::from_fn(n, m, |i, j| full[(i % rank, j)]),
        ),
        (
            "duplicated columns",
            DMatrix::from_fn(n, m, |i, j| full[(i, j % rank)]),
        ),
        ("centred cosines", curves),
        ("decaying", left * decay),
    ]
}

/// `svd` decomposes `a`, whose singular values are `expected`.
fn assert_svd(name: &str, a: &DMatrix<f64>, svd: &SVD<f64, Dyn, Dyn>, expected: &[f64]) {
    let (u, v_t) = (svd.u.as_ref().unwrap(), svd.v_t.as_ref().unwrap());
    let k = a.nrows().min(a.ncols());
    assert_eq!((u.shape(), v_t.shape()), ((a.nrows(), k), (k, a.ncols())));
    let norm = a.norm();
    let back = u * DMatrix::from_diagonal(&svd.singular_values) * v_t;
    let error = (back - a).norm();
    assert!(error <= 1e-12 * norm, "{name}: reconstruction {error:e}");
    assert!(defect(u) < 1e-12, "{name}: U {:e}", defect(u));
    let v = v_t.transpose();
    assert!(defect(&v) < 1e-12, "{name}: V {:e}", defect(&v));
    let mut values: Vec<f64> = svd.singular_values.iter().copied().collect();
    values.sort_by(|x, y| y.total_cmp(x));
    assert!(values.iter().all(|&s| s >= 0.0));
    for (s, e) in values.iter().zip(expected) {
        assert!((s - e).abs() <= 1e-12 * norm, "{name}: {s:e} vs {e:e}");
    }
}

#[test]
fn svd_is_correct_for_every_rank_and_shape() {
    for (name, a) in cases() {
        let expected = reference_singular_values(&a);
        assert_svd(&name, &a, &verified_svd(a.clone()).unwrap(), &expected);
        assert_svd(&name, &a, &jacobi_svd(&a), &expected);
        for scale in [1e300, 1e-300] {
            let mut svd = verified_svd(&a * scale).unwrap();
            svd.singular_values /= scale;
            assert_svd(&name, &a, &svd, &expected);
        }
    }
}

fn assert_eigen(name: &str, a: &DMatrix<f64>, eig: &SymmetricEigen<f64, Dyn>, expected: &[f64]) {
    let (norm, q) = (a.norm(), &eig.eigenvectors);
    let back = q * DMatrix::from_diagonal(&eig.eigenvalues) * q.transpose();
    let error = (back - a).norm();
    assert!(error <= 1e-12 * norm, "{name}: reconstruction {error:e}");
    assert!(defect(q) < 1e-12, "{name}: Q {:e}", defect(q));
    let mut values: Vec<f64> = eig.eigenvalues.iter().copied().collect();
    values.sort_by(|x, y| y.total_cmp(x));
    for (s, e) in values.iter().zip(expected) {
        assert!((s - e).abs() <= 1e-12 * norm, "{name}: {s:e} vs {e:e}");
    }
}

/// Positive semidefinite (`A Aᵀ`) and indefinite (`A + Aᵀ`) matrices.
#[test]
fn symmetric_eigen_is_correct_for_every_rank() {
    for (name, a) in cases() {
        let mut matrices = vec![&a * a.transpose()];
        if a.is_square() {
            matrices.push(&a + a.transpose());
        }
        for g in matrices.into_iter().filter(|g| g.amax() > 0.0) {
            let g = &g / g.amax();
            let expected = reference_eigenvalues(g.clone());
            let eig = verified_symmetric_eigen(g.clone(), f64::EPSILON).unwrap();
            assert_eigen(&name, &g, &eig, &expected);
            assert_eigen(
                &name,
                &g,
                &ql_symmetric_eigen(g.clone()).unwrap(),
                &expected,
            );
            for scale in [1e300, 1e-300] {
                let mut eig = verified_symmetric_eigen(&g * scale, f64::EPSILON).unwrap();
                eig.eigenvalues /= scale;
                assert_eigen(&name, &g, &eig, &expected);
            }
        }
    }
}

/// Entries down to 1e-280 make nalgebra's rotations underflow; its eigendecomposition
/// returns NaN for some of these matrices.
#[test]
fn strongly_graded_matrices() {
    for n in [12, 40] {
        let mut a = random(n, n + 1, 5);
        for (i, mut row) in a.row_iter_mut().enumerate() {
            row *= 10f64.powi(-7 * i as i32);
        }
        let a = &a / a.amax();
        let svd = verified_svd(a.clone()).unwrap();
        let sv: Vec<f64> = jacobi_svd(&a).singular_values.iter().copied().collect();
        assert_svd("graded", &a, &svd, &sv);
        let g = &a * a.transpose();
        let squares: Vec<f64> = sv.iter().map(|s| s * s).collect();
        let eig = verified_symmetric_eigen(g.clone(), f64::EPSILON).unwrap();
        assert_eigen("graded", &g, &eig, &squares);
    }
}

/// An accurate result of nalgebra is returned unchanged, and the check does reject the
/// inaccurate ones.
#[test]
fn accurate_results_are_returned_bit_identical() {
    let same = |a: &DMatrix<f64>, b: &DMatrix<f64>| {
        a.iter()
            .zip(b.iter())
            .all(|(x, y)| x.to_bits() == y.to_bits())
    };
    let (mut kept, mut replaced) = (0, 0);
    for (name, a) in cases() {
        if a.amax() == 0.0 {
            continue;
        }
        let plain = SVD::new_unordered(a.clone(), true, true);
        let checked = verified_svd(a.clone()).unwrap();
        let (u, v_t) = (plain.u.as_ref().unwrap(), plain.v_t.as_ref().unwrap());
        let back = u * DMatrix::from_diagonal(&plain.singular_values) * v_t;
        let error = (back - &a).norm() / a.norm();
        let tol = tolerance(a.nrows().max(a.ncols()));
        if error < 0.1 * tol {
            assert!(same(u, checked.u.as_ref().unwrap()), "{name}");
            assert!(same(v_t, checked.v_t.as_ref().unwrap()), "{name}");
            assert_eq!(plain.singular_values, checked.singular_values, "{name}");
            kept += 1;
        } else if error > 100.0 * tol {
            assert!(!same(u, checked.u.as_ref().unwrap()), "{name}");
            replaced += 1;
        }
    }
    assert!(kept > 100, "{kept}");
    // Zero once nalgebra is fixed; then the fallback can go.
    assert!(replaced > 0);
}

#[test]
fn zero_matrix_has_orthonormal_vectors() {
    for (n, m) in [(4, 3), (3, 4), (3, 3)] {
        let zero = DMatrix::zeros(n, m);
        assert_svd(
            "zero",
            &zero,
            &verified_svd(zero.clone()).unwrap(),
            &[0.0; 3],
        );
        assert_svd("zero", &zero, &jacobi_svd(&zero), &[0.0; 3]);
    }
}

/// The checks reject matrices that are not orthonormal, and accept rounding errors.
#[test]
fn checks_of_orthonormal_vectors() {
    let tol = tolerance(6);
    let q = random(6, 6, 11).qr().q();
    let (rows, columns) = (q.rows(0, 3).into_owned(), q.columns(0, 3).into_owned());
    assert!(has_orthonormal_columns(&columns, tol) && has_orthonormal_rows(&rows, tol));
    for error in [0.1, 1e-3, 1e-9] {
        let mut a = columns.clone();
        a.column_mut(1).scale_mut(1.0 + error);
        assert!(!has_orthonormal_columns(&a, tol), "{error}");
        let mut a = rows.clone();
        a.row_mut(2).scale_mut(1.0 - error);
        assert!(!has_orthonormal_rows(&a, tol), "{error}");
        // Unit length, but not orthogonal
        let mut a = columns.clone();
        let tilted = (a.column(0) + error * a.column(1)).normalize();
        a.set_column(0, &tilted);
        assert!(!has_orthonormal_columns(&a, tol), "{error}");
        assert!(!has_orthonormal_rows(&a.transpose(), tol), "{error}");
    }
}

#[test]
fn numerical_rank_by_hand() {
    // Rows below 2 eps |R| = 4.4e-13 do not count.
    let r = |last: f64| DMatrix::from_diagonal(&DVector::from_vec(vec![1000.0, 1.0, last]));
    assert_eq!(numerical_rank(&r(1e-13)), 2);
    assert_eq!(numerical_rank(&r(1e-12)), 3);
    assert_eq!(numerical_rank(&DMatrix::zeros(3, 3)), 0);
}
