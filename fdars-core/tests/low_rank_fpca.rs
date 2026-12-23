//! FPCA of curves of exact low rank (GH #120): r components reproduce rank-r curves. Runs
//! with either SVD backend (`linalg`: faer, otherwise nalgebra).

use fdars_core::matrix::FdMatrix;
use fdars_core::regression::fdata_to_pc;
use std::f64::consts::PI;

/// Pseudo-random coefficients in (-1, 1).
fn coef(i: usize, k: usize) -> f64 {
    2.0 * ((i + 1) as f64 * [2.0f64, 3.0, 5.0][k].sqrt()).fract() - 1.0
}

/// `x_i(t) = sum_{k < rank} c_ik cos((k + 1) π t / L)` on `m` points of `[0, L]`.
fn curves(n: usize, grid: &[f64], length: f64, rank: usize) -> FdMatrix {
    let mut data = FdMatrix::zeros(n, grid.len());
    for (j, &t) in grid.iter().enumerate() {
        for i in 0..n {
            data[(i, j)] = (0..rank)
                .map(|k| coef(i, k) * ((k + 1) as f64 * PI * t / length).cos())
                .sum();
        }
    }
    data
}

fn check(n: usize, m: usize, rank: usize, length: f64) {
    let grid: Vec<f64> = (0..m).map(|j| length * j as f64 / (m - 1) as f64).collect();
    let data = curves(n, &grid, length, rank);
    let fit = fdata_to_pc(&data, rank, &grid).unwrap();
    let what = format!("{n}x{m}, rank {rank}, L = {length}");
    let mut error = 0.0_f64;
    for i in 0..n {
        for j in 0..m {
            let fitted: f64 = (0..rank)
                .map(|k| fit.scores[(i, k)] * fit.rotation[(j, k)])
                .sum();
            error = error.max((fit.mean[j] + fitted - data[(i, j)]).abs());
        }
    }
    assert!(error < 1e-10, "{what}: reconstruction error {error:e}");
    // The singular values carry the whole integrated variance of the curves.
    let total: f64 = (0..m)
        .map(|j| fit.weights[j] * (0..n).map(|i| fit.centered[(i, j)].powi(2)).sum::<f64>())
        .sum();
    let explained: f64 = fit.singular_values.iter().map(|s| s * s).sum();
    assert!(
        (explained / total - 1.0).abs() < 1e-10,
        "{what}: singular values explain {explained} of {total}"
    );
}

#[test]
fn low_rank_curves_are_reproduced() {
    for (n, m) in [(40, 41), (40, 101), (80, 101), (120, 51)] {
        for rank in 1..=3 {
            for length in [1.0, 2.0, 5.0, 10.0, 100.0] {
                check(n, m, rank, length);
            }
        }
    }
}
