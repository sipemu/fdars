// Depends on nalgebra only. Checked with 0.33.2 on x86_64-unknown-linux-gnu.
use nalgebra::{DMatrix, SymmetricEigen, SVD};

fn svd_error(name: &str, a: DMatrix<f64>) {
    let svd = SVD::new(a.clone(), true, true);
    let s = svd.singular_values.clone();
    let u = svd.u.clone().unwrap();
    let orthogonality = (u.transpose() * &u - DMatrix::identity(u.ncols(), u.ncols())).norm();
    let error = (svd.recompose().unwrap() - &a).norm() / a.norm();
    println!("{name}: |U S V^T - A| / |A| = {error:.1e}, |U^T U - I| = {orthogonality:.1e}");
    println!("  largest singular value {:.6}, |A| = {:.6}", s[0], a.norm());
}

fn main() {
    #[rustfmt::skip]
    let rank1 = DMatrix::from_row_slice(5, 5, &[
        -9., -9., -3., -9., -9.,
        -9., -9., -3., -9., -9.,
         0.,  0.,  0.,  0.,  0.,
         9.,  9.,  3.,  9.,  9.,
        -3., -3., -1., -3., -3.,
    ]);
    svd_error("rank 1, 5x5", rank1);
    #[rustfmt::skip]
    let rank2 = DMatrix::from_row_slice(3, 3, &[
        -4., -4.,  5.,
        -4.,  4.,  6.,
         2.,  6., -2.,
    ]);
    svd_error("rank 2, 3x3", rank2);
    svd_error(
        "2x2, full rank, condition 5e8",
        DMatrix::from_row_slice(2, 2, &[1.0, 2.0, 0.0, 1e-8]),
    );

    // Eigenvalues 1 and 2, well separated.
    let a = DMatrix::from_row_slice(2, 2, &[1.0, 1e-7, 1e-7, 2.0]);
    let eig = SymmetricEigen::new(a.clone());
    println!("SymmetricEigen 2x2: |Q L Q^T - A| = {:.1e}", (eig.recompose() - &a).norm());
}
