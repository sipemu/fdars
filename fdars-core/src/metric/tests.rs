use super::*;
use crate::test_helpers::uniform_grid;
use std::f64::consts::PI;

#[test]
fn test_lp_self_distance() {
    let data = FdMatrix::from_column_major(vec![0.0, 1.0, 1.0, 2.0], 2, 2).unwrap();
    let argvals = vec![0.0, 1.0];
    let dist = lp_self(&data, LpDomain::OneD { argvals: &argvals }, 2.0, &[]);
    assert!((dist[(0, 1)] - 1.0).abs() < 0.1);
}

#[test]
fn test_lp_self_symmetric() {
    let n = 5;
    let m = 20;
    let argvals = uniform_grid(m);
    let mut flat = vec![0.0; n * m];
    for i in 0..n {
        for j in 0..m {
            flat[i + j * n] = (2.0 * PI * argvals[j] * (i as f64 + 1.0)).sin();
        }
    }
    let data = FdMatrix::from_column_major(flat, n, m).unwrap();
    let dist = lp_self(&data, LpDomain::OneD { argvals: &argvals }, 2.0, &[]);
    for i in 0..n {
        for j in 0..n {
            assert!(
                (dist[(i, j)] - dist[(j, i)]).abs() < 1e-10,
                "Distance matrix should be symmetric"
            );
        }
    }
}

#[test]
fn test_lp_self_diagonal_zero() {
    let n = 4;
    let m = 15;
    let argvals = uniform_grid(m);
    let flat: Vec<f64> = (0..(n * m)).map(|i| i as f64 * 0.1).collect();
    let data = FdMatrix::from_column_major(flat, n, m).unwrap();
    let dist = lp_self(&data, LpDomain::OneD { argvals: &argvals }, 2.0, &[]);
    for i in 0..n {
        assert!(dist[(i, i)].abs() < 1e-10, "Self-distance should be zero");
    }
}

#[test]
fn test_lp_cross_shape() {
    let n1 = 3;
    let n2 = 4;
    let m = 20;
    let argvals = uniform_grid(m);
    let data1 = FdMatrix::from_column_major((0..(n1 * m)).map(|i| i as f64 * 0.1).collect(), n1, m)
        .unwrap();
    let data2 = FdMatrix::from_column_major((0..(n2 * m)).map(|i| i as f64 * 0.2).collect(), n2, m)
        .unwrap();
    let dist = lp_cross(
        &data1,
        &data2,
        LpDomain::OneD { argvals: &argvals },
        2.0,
        &[],
    );
    assert_eq!(dist.nrows(), n1);
    assert_eq!(dist.ncols(), n2);
}

#[test]
fn test_lp_invalid() {
    let empty = FdMatrix::zeros(0, 0);
    assert!(lp_self(&empty, LpDomain::OneD { argvals: &[] }, 2.0, &[]).is_empty());
    assert!(lp_cross(&empty, &empty, LpDomain::OneD { argvals: &[] }, 2.0, &[]).is_empty());
}

#[test]
fn test_dtw_distance() {
    let x = vec![1.0, 2.0, 3.0];
    let y = vec![1.0, 2.0, 3.0];
    let dist = dtw_distance(&x, &y, 2.0, 10);
    assert!((dist - 0.0).abs() < 1e-10);
}

#[test]
fn test_dtw_distance_different() {
    let x = vec![1.0, 2.0, 3.0];
    let y = vec![2.0, 3.0, 4.0];
    let dist = dtw_distance(&x, &y, 1.0, 10);
    assert!(
        dist > 0.0,
        "Different curves should have positive DTW distance"
    );
}

#[test]
fn test_dtw_self_symmetric() {
    let n = 4;
    let m = 15;
    let data =
        FdMatrix::from_column_major((0..(n * m)).map(|i| i as f64 * 0.1).collect(), n, m).unwrap();
    let dist = dtw_self_1d(&data, 2.0, 5);
    for i in 0..n {
        for j in 0..n {
            assert!(
                (dist[(i, j)] - dist[(j, i)]).abs() < 1e-10,
                "DTW matrix should be symmetric"
            );
        }
    }
}

#[test]
fn test_dtw_invalid() {
    let empty = FdMatrix::zeros(0, 0);
    assert!(dtw_self_1d(&empty, 2.0, 5).is_empty());
}

#[test]
fn test_hausdorff_self_symmetric() {
    let n = 4;
    let m = 15;
    let argvals = uniform_grid(m);
    let data = crate::test_helpers::sin_matrix(n, m, 0.1);
    let dist = hausdorff_self(&data, &argvals, None, crate::dim::Dim::One);
    for i in 0..n {
        for j in 0..n {
            assert!(
                (dist[(i, j)] - dist[(j, i)]).abs() < 1e-10,
                "Hausdorff matrix should be symmetric"
            );
        }
    }
}

#[test]
fn test_hausdorff_self_diagonal_zero() {
    let n = 3;
    let m = 10;
    let argvals = uniform_grid(m);
    let data =
        FdMatrix::from_column_major((0..(n * m)).map(|i| i as f64 * 0.1).collect(), n, m).unwrap();
    let dist = hausdorff_self(&data, &argvals, None, crate::dim::Dim::One);
    for i in 0..n {
        assert!(dist[(i, i)].abs() < 1e-10, "Self-distance should be zero");
    }
}

#[test]
fn test_hausdorff_invalid() {
    let empty = FdMatrix::zeros(0, 0);
    assert!(hausdorff_self(&empty, &[], None, crate::dim::Dim::One).is_empty());
}

#[test]
fn test_fourier_self_symmetric() {
    let n = 4;
    let m = 32;
    let data = crate::test_helpers::sin_matrix(n, m, 0.1);
    let dist = fourier_self_1d(&data, 5);
    for i in 0..n {
        for j in 0..n {
            assert!(
                (dist[(i, j)] - dist[(j, i)]).abs() < 1e-10,
                "Fourier distance should be symmetric"
            );
        }
    }
}

#[test]
fn test_fourier_self_diagonal_zero() {
    let n = 3;
    let m = 32;
    let data =
        FdMatrix::from_column_major((0..(n * m)).map(|i| (i as f64 * 0.2).cos()).collect(), n, m)
            .unwrap();
    let dist = fourier_self_1d(&data, 8);
    for i in 0..n {
        assert!(dist[(i, i)].abs() < 1e-10, "Self-distance should be zero");
    }
}

#[test]
fn test_fourier_invalid() {
    let empty = FdMatrix::zeros(0, 0);
    assert!(fourier_self_1d(&empty, 5).is_empty());
}

#[test]
fn test_hshift_self_symmetric() {
    let n = 4;
    let m = 20;
    let argvals = uniform_grid(m);
    let data = crate::test_helpers::sin_matrix(n, m, 0.1);
    let dist = hshift_self_1d(&data, &argvals, 3);
    for i in 0..n {
        for j in 0..n {
            assert!(
                (dist[(i, j)] - dist[(j, i)]).abs() < 1e-10,
                "Hshift distance should be symmetric"
            );
        }
    }
}

#[test]
fn test_hshift_invalid() {
    let empty = FdMatrix::zeros(0, 0);
    assert!(hshift_self_1d(&empty, &[], 3).is_empty());
}

#[test]
fn test_hausdorff_3d_identical() {
    let points1 = vec![(0.0, 0.0, 0.0), (1.0, 1.0, 1.0)];
    let points2 = vec![(0.0, 0.0, 0.0), (1.0, 1.0, 1.0)];
    let dist = hausdorff_3d(&points1, &points2);
    assert!(
        dist.abs() < 1e-10,
        "Identical point sets should have zero distance"
    );
}

#[test]
fn test_hausdorff_3d_different() {
    let points1 = vec![(0.0, 0.0, 0.0)];
    let points2 = vec![(1.0, 1.0, 1.0)];
    let dist = hausdorff_3d(&points1, &points2);
    let expected = (3.0_f64).sqrt();
    assert!(
        (dist - expected).abs() < 1e-10,
        "Expected {}, got {}",
        expected,
        dist
    );
}

#[test]
fn test_lp_2d_symmetric() {
    let n = 3;
    let m1 = 4;
    let m2 = 5;
    let argvals_s = uniform_grid(m1);
    let argvals_t = uniform_grid(m2);
    let n_points = m1 * m2;
    let data = FdMatrix::from_column_major(
        (0..(n * n_points)).map(|i| i as f64 * 0.1).collect(),
        n,
        n_points,
    )
    .unwrap();
    let dist = lp_self(
        &data,
        LpDomain::TwoD {
            argvals_s: &argvals_s,
            argvals_t: &argvals_t,
        },
        2.0,
        &[],
    );
    for i in 0..n {
        for j in 0..n {
            assert!(
                (dist[(i, j)] - dist[(j, i)]).abs() < 1e-10,
                "2D Lp distance should be symmetric"
            );
        }
    }
}

#[test]
fn test_lp_2d_invalid() {
    let empty = FdMatrix::zeros(0, 0);
    assert!(lp_self(
        &empty,
        LpDomain::TwoD {
            argvals_s: &[],
            argvals_t: &[]
        },
        2.0,
        &[]
    )
    .is_empty());
}

#[test]
fn test_hausdorff_2d_symmetric() {
    let n = 3;
    let m1 = 4;
    let m2 = 5;
    let argvals_s = uniform_grid(m1);
    let argvals_t = uniform_grid(m2);
    let n_points = m1 * m2;
    let data = FdMatrix::from_column_major(
        (0..(n * n_points))
            .map(|i| (i as f64 * 0.1).sin())
            .collect(),
        n,
        n_points,
    )
    .unwrap();
    let dist = hausdorff_self(&data, &argvals_s, Some(&argvals_t), crate::dim::Dim::Two);
    for i in 0..n {
        for j in 0..n {
            assert!(
                (dist[(i, j)] - dist[(j, i)]).abs() < 1e-10,
                "2D Hausdorff should be symmetric"
            );
        }
    }
}

#[test]
fn test_hausdorff_2d_invalid() {
    let empty = FdMatrix::zeros(0, 0);
    assert!(hausdorff_self(&empty, &[], Some(&[]), crate::dim::Dim::Two).is_empty());
}

#[test]
fn test_hausdorff_cross_1d() {
    let n1 = 3;
    let n2 = 4;
    let m = 15;
    let argvals = uniform_grid(m);
    let data1 = FdMatrix::from_column_major(
        (0..(n1 * m)).map(|i| (i as f64 * 0.1).sin()).collect(),
        n1,
        m,
    )
    .unwrap();
    let data2 = FdMatrix::from_column_major(
        (0..(n2 * m)).map(|i| (i as f64 * 0.2).cos()).collect(),
        n2,
        m,
    )
    .unwrap();
    let dist = hausdorff_cross(&data1, &data2, &argvals, None, crate::dim::Dim::One);
    assert_eq!(dist.nrows(), n1);
    assert_eq!(dist.ncols(), n2);
    for j in 0..n2 {
        for i in 0..n1 {
            assert!(
                dist[(i, j)] >= 0.0,
                "Hausdorff cross distance should be non-negative"
            );
            assert!(
                dist[(i, j)].is_finite(),
                "Hausdorff cross distance should be finite"
            );
        }
    }
    let self_dist = hausdorff_self(&data1, &argvals, None, crate::dim::Dim::One);
    let cross_self = hausdorff_cross(&data1, &data1, &argvals, None, crate::dim::Dim::One);
    for i in 0..n1 {
        assert!(
            (cross_self[(i, i)] - self_dist[(i, i)]).abs() < 1e-10,
            "Cross-self diagonal should match self diagonal at {}",
            i
        );
    }
}

#[test]
fn test_dtw_cross_1d() {
    let n1 = 3;
    let n2 = 4;
    let m = 15;
    let data1 = FdMatrix::from_column_major(
        (0..(n1 * m)).map(|i| (i as f64 * 0.1).sin()).collect(),
        n1,
        m,
    )
    .unwrap();
    let data2 = FdMatrix::from_column_major(
        (0..(n2 * m)).map(|i| (i as f64 * 0.2).cos()).collect(),
        n2,
        m,
    )
    .unwrap();
    let dist = dtw_cross_1d(&data1, &data2, 2.0, 5);
    assert_eq!(dist.nrows(), n1);
    assert_eq!(dist.ncols(), n2);
    for j in 0..n2 {
        for i in 0..n1 {
            assert!(
                dist[(i, j)] >= 0.0,
                "DTW cross distance should be non-negative"
            );
            assert!(
                dist[(i, j)].is_finite(),
                "DTW cross distance should be finite"
            );
        }
    }
    let data_same = FdMatrix::from_column_major(
        (0..(n1 * m)).map(|i| (i as f64 * 0.1).sin()).collect(),
        n1,
        m,
    )
    .unwrap();
    let cross_self = dtw_cross_1d(&data_same, &data_same, 2.0, 5);
    for i in 0..n1 {
        assert!(
            cross_self[(i, i)] < 1e-8,
            "DTW self-distance should be ~0, got {}",
            cross_self[(i, i)]
        );
    }
}

#[test]
fn test_fourier_cross_1d() {
    let n1 = 3;
    let n2 = 4;
    let m = 32;
    let data1 = FdMatrix::from_column_major(
        (0..(n1 * m)).map(|i| (i as f64 * 0.1).sin()).collect(),
        n1,
        m,
    )
    .unwrap();
    let data2 = FdMatrix::from_column_major(
        (0..(n2 * m)).map(|i| (i as f64 * 0.2).cos()).collect(),
        n2,
        m,
    )
    .unwrap();
    let dist = fourier_cross_1d(&data1, &data2, 5);
    assert_eq!(dist.nrows(), n1);
    assert_eq!(dist.ncols(), n2);
    for j in 0..n2 {
        for i in 0..n1 {
            assert!(
                dist[(i, j)] >= 0.0,
                "Fourier cross distance should be non-negative"
            );
            assert!(
                dist[(i, j)].is_finite(),
                "Fourier cross distance should be finite"
            );
        }
    }
}

#[test]
fn test_hshift_cross_1d() {
    let n1 = 3;
    let n2 = 4;
    let m = 20;
    let argvals = uniform_grid(m);
    let data1 = FdMatrix::from_column_major(
        (0..(n1 * m)).map(|i| (i as f64 * 0.1).sin()).collect(),
        n1,
        m,
    )
    .unwrap();
    let data2 = FdMatrix::from_column_major(
        (0..(n2 * m)).map(|i| (i as f64 * 0.2).cos()).collect(),
        n2,
        m,
    )
    .unwrap();
    let dist = hshift_cross_1d(&data1, &data2, &argvals, 3);
    assert_eq!(dist.nrows(), n1);
    assert_eq!(dist.ncols(), n2);
    for j in 0..n2 {
        for i in 0..n1 {
            assert!(
                dist[(i, j)] >= 0.0,
                "Hshift cross distance should be non-negative"
            );
            assert!(
                dist[(i, j)].is_finite(),
                "Hshift cross distance should be finite"
            );
        }
    }
}

#[test]
fn test_hausdorff_self_2d_properties() {
    let n = 3;
    let m1 = 4;
    let m2 = 5;
    let argvals_s = uniform_grid(m1);
    let argvals_t = uniform_grid(m2);
    let n_points = m1 * m2;
    let data = FdMatrix::from_column_major(
        (0..(n * n_points))
            .map(|i| (i as f64 * 0.1).sin())
            .collect(),
        n,
        n_points,
    )
    .unwrap();
    let dist = hausdorff_self(&data, &argvals_s, Some(&argvals_t), crate::dim::Dim::Two);
    for i in 0..n {
        assert!(
            dist[(i, i)].abs() < 1e-10,
            "Hausdorff 2D self-distance should be zero on diagonal"
        );
    }
    for i in 0..n {
        for j in 0..n {
            assert!(
                (dist[(i, j)] - dist[(j, i)]).abs() < 1e-10,
                "Hausdorff 2D should be symmetric"
            );
        }
    }
}

#[test]
fn test_hausdorff_cross_2d() {
    let n1 = 2;
    let n2 = 3;
    let m1 = 4;
    let m2 = 5;
    let argvals_s = uniform_grid(m1);
    let argvals_t = uniform_grid(m2);
    let n_points = m1 * m2;
    let data1 = FdMatrix::from_column_major(
        (0..(n1 * n_points))
            .map(|i| (i as f64 * 0.1).sin())
            .collect(),
        n1,
        n_points,
    )
    .unwrap();
    let data2 = FdMatrix::from_column_major(
        (0..(n2 * n_points))
            .map(|i| (i as f64 * 0.2).cos())
            .collect(),
        n2,
        n_points,
    )
    .unwrap();
    let dist = hausdorff_cross(
        &data1,
        &data2,
        &argvals_s,
        Some(&argvals_t),
        crate::dim::Dim::Two,
    );
    assert_eq!(dist.nrows(), n1);
    assert_eq!(dist.ncols(), n2);
    for j in 0..n2 {
        for i in 0..n1 {
            assert!(
                dist[(i, j)] >= 0.0,
                "Hausdorff cross 2D should be non-negative"
            );
            assert!(
                dist[(i, j)].is_finite(),
                "Hausdorff cross 2D should be finite"
            );
        }
    }
}

#[test]
fn test_lp_cross() {
    let n1 = 2;
    let n2 = 3;
    let m1 = 4;
    let m2 = 5;
    let argvals_s = uniform_grid(m1);
    let argvals_t = uniform_grid(m2);
    let n_points = m1 * m2;
    let data1 = FdMatrix::from_column_major(
        (0..(n1 * n_points))
            .map(|i| (i as f64 * 0.1).sin())
            .collect(),
        n1,
        n_points,
    )
    .unwrap();
    let data2 = FdMatrix::from_column_major(
        (0..(n2 * n_points))
            .map(|i| (i as f64 * 0.2).cos())
            .collect(),
        n2,
        n_points,
    )
    .unwrap();
    let dist = lp_cross(
        &data1,
        &data2,
        LpDomain::TwoD {
            argvals_s: &argvals_s,
            argvals_t: &argvals_t,
        },
        2.0,
        &[],
    );
    assert_eq!(dist.nrows(), n1);
    assert_eq!(dist.ncols(), n2);
    for j in 0..n2 {
        for i in 0..n1 {
            assert!(dist[(i, j)] >= 0.0, "Lp cross 2D should be non-negative");
            assert!(dist[(i, j)].is_finite(), "Lp cross 2D should be finite");
        }
    }
    let user_weights: Vec<f64> = vec![1.0; n_points];
    let dist_w = lp_cross(
        &data1,
        &data2,
        LpDomain::TwoD {
            argvals_s: &argvals_s,
            argvals_t: &argvals_t,
        },
        2.0,
        &user_weights,
    );
    assert_eq!(dist_w.nrows(), n1);
    assert_eq!(dist_w.ncols(), n2);
}

#[test]
fn test_lp_self_2d_with_user_weights() {
    let n = 3;
    let m1 = 4;
    let m2 = 5;
    let argvals_s = uniform_grid(m1);
    let argvals_t = uniform_grid(m2);
    let n_points = m1 * m2;
    let data = FdMatrix::from_column_major(
        (0..(n * n_points)).map(|i| i as f64 * 0.1).collect(),
        n,
        n_points,
    )
    .unwrap();
    let user_weights: Vec<f64> = vec![2.0; n_points];
    let dist = lp_self(
        &data,
        LpDomain::TwoD {
            argvals_s: &argvals_s,
            argvals_t: &argvals_t,
        },
        2.0,
        &user_weights,
    );
    assert_eq!(dist.nrows(), n);
    assert_eq!(dist.ncols(), n);
    for i in 0..n {
        assert!(
            dist[(i, i)].abs() < 1e-10,
            "Weighted Lp 2D self-distance should be zero on diagonal"
        );
    }
    for i in 0..n {
        for j in 0..n {
            assert!(
                (dist[(i, j)] - dist[(j, i)]).abs() < 1e-10,
                "Weighted Lp 2D should be symmetric"
            );
        }
    }
}

#[test]
fn test_nan_lp_no_panic() {
    let m = 10;
    let argvals: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
    let mut data_vec = vec![1.0; 3 * m];
    data_vec[5] = f64::NAN;
    let data = FdMatrix::from_column_major(data_vec, 3, m).unwrap();
    let w = vec![1.0; m];
    let dm = lp_self(&data, LpDomain::OneD { argvals: &argvals }, 2.0, &w);
    assert_eq!(dm.nrows(), 3);
}

#[test]
fn test_n1_self_metric() {
    let m = 10;
    let argvals: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
    let data = FdMatrix::from_column_major(vec![1.0; m], 1, m).unwrap();
    let w = vec![1.0; m];
    let dm = lp_self(&data, LpDomain::OneD { argvals: &argvals }, 2.0, &w);
    assert_eq!(dm.shape(), (1, 1));
    assert!(dm[(0, 0)].abs() < 1e-12);
}

#[test]
fn test_inf_hausdorff() {
    let m = 10;
    let argvals: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
    let mut data_vec = vec![1.0; 2 * m];
    data_vec[0] = f64::INFINITY;
    let data = FdMatrix::from_column_major(data_vec, 2, m).unwrap();
    let dm = hausdorff_self(&data, &argvals, None, crate::dim::Dim::One);
    assert_eq!(dm.nrows(), 2);
    // Should not panic
}

#[test]
fn test_non_uniform_lp() {
    // Non-uniform grid
    let argvals = vec![0.0, 0.1, 0.5, 1.0];
    let m = argvals.len();
    let data_vec: Vec<f64> = vec![
        1.0, 2.0, // col 0
        1.0, 2.0, // col 1
        1.0, 2.0, // col 2
        1.0, 2.0, // col 3
    ];
    let data = FdMatrix::from_column_major(data_vec, 2, m).unwrap();
    let w = vec![1.0; m];
    let dm = lp_self(&data, LpDomain::OneD { argvals: &argvals }, 2.0, &w);
    assert_eq!(dm.shape(), (2, 2));
    // Constant offset curves: distance should be > 0
    assert!(dm[(0, 1)] > 0.0);
}

// -- Soft-DTW tests --

#[test]
fn test_softmin3_approaches_hard_min() {
    let (a, b, c) = (1.0, 3.0, 5.0);
    // Small gamma -> hard min
    let result = soft_dtw::softmin3(a, b, c, 0.001);
    assert!(
        (result - 1.0).abs() < 0.01,
        "softmin3 with small gamma should approach hard min, got {result}"
    );
}

#[test]
fn test_softmin3_large_gamma() {
    let (a, b, c) = (1.0, 3.0, 5.0);
    // Large gamma -> approaches negative bias from ln(3)
    let result = soft_dtw::softmin3(a, b, c, 1000.0);
    // With very large gamma, softmin3 ~ min - gamma * ln(3)
    assert!(
        result.is_finite(),
        "softmin3 with large gamma should be finite"
    );
}

#[test]
fn test_softmin3_stability_large_values() {
    let result = soft_dtw::softmin3(1e300, 1e300 + 1.0, 1e300 + 2.0, 1.0);
    assert!(
        result.is_finite(),
        "softmin3 should handle large values without overflow"
    );
}

#[test]
fn test_soft_dtw_identical_series() {
    let x = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let div = soft_dtw_divergence(&x, &x, 1.0);
    assert!(
        div.abs() < 1e-10,
        "Divergence of identical series should be ~0, got {div}"
    );
}

#[test]
fn test_soft_dtw_converges_to_hard_dtw() {
    let x = vec![1.0, 2.0, 3.0, 4.0];
    let y = vec![2.0, 3.0, 4.0, 5.0];
    let hard = dtw_distance(&x, &y, 2.0, 10);
    let soft = soft_dtw_distance(&x, &y, 0.001);
    assert!(
        (soft - hard).abs() < 0.1,
        "Soft-DTW with small gamma should approach hard DTW\u{b2}: soft={soft}, hard={hard}"
    );
}

#[test]
fn test_soft_dtw_self_symmetric() {
    let n = 4;
    let m = 10;
    let data = crate::test_helpers::sin_matrix(n, m, 0.2);
    let dist = soft_dtw_self_1d(&data, 1.0);
    for i in 0..n {
        for j in 0..n {
            assert!(
                (dist[(i, j)] - dist[(j, i)]).abs() < 1e-10,
                "Soft-DTW matrix should be symmetric"
            );
        }
    }
}

#[test]
fn test_soft_dtw_cross_vs_self() {
    let n = 3;
    let m = 10;
    let data = crate::test_helpers::sin_matrix(n, m, 0.2);
    let cross = soft_dtw_cross_1d(&data, &data, 1.0);
    let self_mat = soft_dtw_self_1d(&data, 1.0);
    // Off-diagonal entries should match (diagonal differs because self_distance_matrix
    // leaves diagonal as 0, but sdtw(x,x) > 0 for soft-DTW)
    for i in 0..n {
        for j in 0..n {
            if i != j {
                assert!(
                    (cross[(i, j)] - self_mat[(i, j)]).abs() < 1e-10,
                    "Cross(data,data) should match self at ({i},{j})"
                );
            }
        }
    }
}

#[test]
fn test_soft_dtw_divergence_nonneg() {
    let n = 4;
    let m = 10;
    let data = crate::test_helpers::sin_matrix(n, m, 0.3);
    let div = soft_dtw_div_self_1d(&data, 1.0);
    for i in 0..n {
        for j in 0..n {
            assert!(
                div[(i, j)] >= -1e-10,
                "Divergence should be non-negative, got {} at ({i},{j})",
                div[(i, j)]
            );
        }
    }
}

#[test]
fn test_soft_dtw_single_point() {
    let x = vec![3.0];
    let y = vec![5.0];
    let dist = soft_dtw_distance(&x, &y, 1.0);
    let expected = (3.0 - 5.0_f64).powi(2);
    assert!(
        (dist - expected).abs() < 1e-10,
        "Single-point sdtw should be (a-b)\u{b2}, got {dist}, expected {expected}"
    );
}

#[test]
fn test_soft_dtw_barycenter_identical() {
    let m = 10;
    let series: Vec<f64> = (0..m).map(|i| (i as f64 * 0.3).sin()).collect();
    // Stack 5 identical copies
    let mut flat = Vec::with_capacity(5 * m);
    for _ in 0..5 {
        flat.extend_from_slice(&series);
    }
    // Column-major: for n=5, m=10
    let mut col_major = vec![0.0; 5 * m];
    for i in 0..5 {
        for j in 0..m {
            col_major[i + j * 5] = flat[i * m + j];
        }
    }
    let data = FdMatrix::from_column_major(col_major, 5, m).unwrap();
    let result = soft_dtw_barycenter(&data, 1.0, 50, 1e-6);
    assert_eq!(
        result.barycenter.len(),
        m,
        "Barycenter should have length m={m}"
    );
    // With the CORR-01 gradient fix the barycenter gradient of identical series
    // is non-zero (soft-DTW aligns bary across off-diagonal weights), so this is
    // NOT a zero-gradient guard — `_moves_from_mean` / `_shifted` cover that.
    // What this guards is optimizer STABILITY: the inverse-curvature step must
    // converge and keep the barycenter within the data's own amplitude.  The old
    // fixed `lr = 1/n` step diverges to ~10x the data scale (maxabs ~10 on this
    // sub-unit input) and never sets `converged`.
    assert!(
        result.converged,
        "identical-series barycenter must converge (n_iter = {})",
        result.n_iter
    );
    let series_max = series.iter().cloned().fold(0.0_f64, |a, b| a.max(b.abs()));
    let max_abs = result
        .barycenter
        .iter()
        .cloned()
        .fold(0.0_f64, |a, b| a.max(b.abs()));
    assert!(
        max_abs < 2.0 * series_max + 0.5,
        "barycenter must stay within the data amplitude, not diverge \
         (maxabs = {max_abs:.4}, series_max = {series_max:.4})"
    );
    let l2_from_series: f64 = result
        .barycenter
        .iter()
        .zip(series.iter())
        .map(|(b, s)| (b - s).powi(2))
        .sum::<f64>()
        .sqrt();
    assert!(
        l2_from_series < 0.5,
        "barycenter of identical series should stay close to the series \
         (L2 = {l2_from_series:.4}, expected < 0.5)"
    );
}

#[test]
fn test_soft_dtw_barycenter_shifted() {
    let m = 20;
    let n = 3;
    // Create shifted copies: sin(t), sin(t)+1, sin(t)+2
    let mut col_major = vec![0.0; n * m];
    for i in 0..n {
        for j in 0..m {
            let t = j as f64 / (m - 1) as f64;
            col_major[i + j * n] = (2.0 * PI * t).sin() + i as f64;
        }
    }

    // Compute pointwise mean of input series inline (before moving col_major).
    // No call to private init_barycenter_mean — recomputed directly here.
    let mut pointwise_mean = vec![0.0_f64; m];
    for i in 0..n {
        for j in 0..m {
            pointwise_mean[j] += col_major[i + j * n];
        }
    }
    for v in &mut pointwise_mean {
        *v /= n as f64;
    }

    let data = FdMatrix::from_column_major(col_major, n, m).unwrap();
    let result = soft_dtw_barycenter(&data, 1.0, 100, 1e-6);

    // The stable inverse-curvature step converges on these vertically-shifted
    // sinusoids; a broken step size would diverge and never set the flag.
    assert!(
        result.converged,
        "shifted-series barycenter must converge (n_iter = {})",
        result.n_iter
    );

    // Barycenter should be approximately sin(t)+1 (the middle of the shifts).
    let mean_val: f64 = result.barycenter.iter().sum::<f64>() / m as f64;
    assert!(
        (mean_val - 1.0).abs() < 0.2,
        "Barycenter mean should be ~1.0 (middle of shifts), got {mean_val}"
    );

    // Stay bounded within the data range [sin+0 .. sin+2] ⊂ [-1, 3] — the old
    // divergent fixed-lr step blew this past ~10.
    let max_abs = result
        .barycenter
        .iter()
        .cloned()
        .fold(0.0_f64, |a, b| a.max(b.abs()));
    assert!(
        max_abs < 4.0,
        "barycenter must stay within the data range, not diverge (maxabs = {max_abs:.4})"
    );

    // Tightening: the corrected gradient (CORR-01) drives the barycenter
    // measurably away from the pointwise mean.  A zero-gradient (buggy) barycenter
    // never moves (L2 = 0.0); the correct gradient + stable step yields L2 ~ 1.0.
    let l2_from_mean: f64 = result
        .barycenter
        .iter()
        .zip(pointwise_mean.iter())
        .map(|(b, pm)| (b - pm).powi(2))
        .sum::<f64>()
        .sqrt();
    assert!(
        l2_from_mean > 0.1,
        "Barycenter must move from pointwise mean after CORR-01 fix (L2 = {l2_from_mean:.6}, expected > 0.1)"
    );
}

/// SC#1(b): barycenter of non-identical series must land measurably far (in L2)
/// from the pointwise mean.  On the BUGGY code the gradient is all-zero and
/// the barycenter stays exactly at the pointwise mean (L2 = 0.0); after the
/// CORR-01 endpoint-skip fix the gradient drives the barycenter away.
///
/// Phase-shifted sinusoids are used (not pure vertical shifts) per RESEARCH.md
/// Pitfall 2: pure vertical shifts can make the pointwise mean a near-optimal
/// barycenter shape, giving artificially small movement.
#[test]
fn test_soft_dtw_barycenter_moves_from_mean() {
    let m = 20;
    // Use 3 mildly phase-shifted sinusoids (shifts 0, 0.05, -0.05) whose pointwise
    // mean is NON-zero.  The previous 4-shift case (0, 0.25, 0.5, 0.75) produced a
    // perfectly zero pointwise mean — the L-BFGS optimizer correctly identifies zero
    // gradient at that symmetric initialization and reports convergence without moving.
    // This replacement uses asymmetric shifts so the mean is nonzero and the gradient
    // at initialization is nonzero (preserving the CORR-01 non-zero-gradient assertion).
    let shifts = [0.0_f64, 0.05, -0.05];
    let n = shifts.len();

    let mut col_major = vec![0.0_f64; n * m];
    for (i, &s) in shifts.iter().enumerate() {
        for j in 0..m {
            let t = j as f64 / (m - 1) as f64;
            col_major[i + j * n] = (2.0 * PI * (t + s)).sin();
        }
    }

    // Compute pointwise mean inline (not via private init_barycenter_mean).
    let mut pointwise_mean = vec![0.0_f64; m];
    for i in 0..n {
        for j in 0..m {
            pointwise_mean[j] += col_major[i + j * n];
        }
    }
    for v in &mut pointwise_mean {
        *v /= n as f64;
    }

    let data = FdMatrix::from_column_major(col_major, n, m).unwrap();
    let result = soft_dtw_barycenter(&data, 1.0, 100, 1e-6);

    // L2 distance from pointwise mean.
    // Buggy-code (zero gradient): L2 = 0.0.
    // Fixed-code (real gradient + L-BFGS): L2 is measurably > 0.05 over m=20 points.
    let l2_from_mean: f64 = result
        .barycenter
        .iter()
        .zip(pointwise_mean.iter())
        .map(|(b, pm)| (b - pm).powi(2))
        .sum::<f64>()
        .sqrt();
    assert!(
        l2_from_mean > 0.05,
        "Barycenter must move from pointwise mean after CORR-01 fix \
         (L2 = {l2_from_mean:.6}, expected > 0.05). \
         If L2 = 0.0, the endpoint-seed bug is present."
    );

    // The L-BFGS step keeps the barycenter within the amplitude of the input sinusoids.
    let max_abs = result
        .barycenter
        .iter()
        .cloned()
        .fold(0.0_f64, |a, b| a.max(b.abs()));
    assert!(
        max_abs < 2.0,
        "barycenter must stay bounded within the data amplitude, not diverge \
         (maxabs = {max_abs:.4})"
    );
}

#[test]
fn test_soft_dtw_empty() {
    let empty = FdMatrix::zeros(0, 0);
    assert!(soft_dtw_self_1d(&empty, 1.0).is_empty());
    assert!(soft_dtw_cross_1d(&empty, &empty, 1.0).is_empty());
    assert!(soft_dtw_div_self_1d(&empty, 1.0).is_empty());
}

#[test]
fn test_soft_dtw_gamma_effect() {
    let x = vec![0.0, 1.0, 0.0];
    let y = vec![0.0, 0.0, 1.0];
    let d_small = soft_dtw_distance(&x, &y, 0.01);
    let d_large = soft_dtw_distance(&x, &y, 10.0);
    // Larger gamma produces more smoothing (smaller soft-dtw value due to more averaging)
    assert!(
        d_small > d_large || (d_small - d_large).abs() < 1e-5,
        "Larger gamma should generally produce smaller or equal soft-DTW: small={d_small}, large={d_large}"
    );
}

// -- Reference-value tests (tslearn) --

#[test]
fn test_soft_dtw_reference_tslearn_pairwise() {
    // Reference: tslearn.metrics.soft_dtw with (n_timestamps, 1) arrays
    let x = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let y = vec![2.0, 3.0, 4.0, 5.0, 6.0];

    let dxy = soft_dtw_distance(&x, &y, 1.0);
    let dxx = soft_dtw_distance(&x, &x, 1.0);
    let dyy = soft_dtw_distance(&y, &y, 1.0);

    // tslearn reference values (gamma=1.0)
    let dxy_ref = -0.277175357237551;
    let dxx_ref = -2.488408256052583;
    let dyy_ref = -2.488408256052583;

    let rel = |a: f64, b: f64| (a - b).abs() / b.abs().max(1e-10);
    assert!(
        rel(dxy, dxy_ref) < 1e-6,
        "d(x,y): got {dxy}, expected {dxy_ref}"
    );
    assert!(
        rel(dxx, dxx_ref) < 1e-6,
        "d(x,x): got {dxx}, expected {dxx_ref}"
    );
    assert!(
        rel(dyy, dyy_ref) < 1e-6,
        "d(y,y): got {dyy}, expected {dyy_ref}"
    );

    // Divergence = d(x,y) - 0.5*(d(x,x) + d(y,y))
    let div = dxy - 0.5 * (dxx + dyy);
    let div_ref = 2.211232898815032;
    assert!(
        rel(div, div_ref) < 1e-6,
        "divergence: got {div}, expected {div_ref}"
    );
}

#[test]
fn test_soft_dtw_reference_tslearn_gamma_sweep() {
    // Reference: tslearn.metrics.soft_dtw at multiple gamma values
    let x = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let y = vec![2.0, 3.0, 4.0, 5.0, 6.0];

    let cases: [(f64, f64); 3] = [
        (0.1, 1.999963681086807),
        (1.0, -0.277175357237551),
        (10.0, -46.741_092_332_890_21),
    ];

    for (gamma, expected) in cases {
        let actual = soft_dtw_distance(&x, &y, gamma);
        let denom = expected.abs().max(1e-10);
        assert!(
            (actual - expected).abs() / denom < 1e-5,
            "gamma={gamma}: got {actual}, expected {expected}"
        );
    }
}

#[test]
fn test_soft_dtw_divergence_reference_tslearn() {
    let x = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let y = vec![2.0, 3.0, 4.0, 5.0, 6.0];

    let div_xy = soft_dtw_divergence(&x, &y, 1.0);
    let div_ref = 2.211232898815032;
    assert!(
        (div_xy - div_ref).abs() / div_ref.abs() < 1e-6,
        "divergence(x,y): got {div_xy}, expected {div_ref}"
    );

    let div_xx = soft_dtw_divergence(&x, &x, 1.0);
    assert!(
        div_xx.abs() < 1e-6,
        "divergence(x,x) should be ~0, got {div_xx}"
    );
}

// ---------------------------------------------------------------------------
// KL divergence tests
// ---------------------------------------------------------------------------

#[test]
fn test_kl_identical_curves_zero() {
    let m = 20;
    let argvals: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
    let n = 4;
    let mut col_major = vec![0.0; n * m];
    for i in 0..n {
        for j in 0..m {
            col_major[i + j * n] = (2.0 * PI * argvals[j] * (i as f64 + 1.0)).sin().abs() + 0.1;
        }
    }
    let data = FdMatrix::from_column_major(col_major, n, m).unwrap();
    let dist = kl_self_1d(&data, &argvals, 1e-10);
    for i in 0..n {
        assert!(
            dist[(i, i)].abs() < 1e-10,
            "KL self-distance should be zero on diagonal, got {} at ({i},{i})",
            dist[(i, i)]
        );
    }
}

#[test]
fn test_kl_symmetric() {
    let m = 20;
    let argvals: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
    let n = 4;
    let mut col_major = vec![0.0; n * m];
    for i in 0..n {
        for j in 0..m {
            col_major[i + j * n] = (2.0 * PI * argvals[j] * (i as f64 + 1.0)).sin().abs() + 0.1;
        }
    }
    let data = FdMatrix::from_column_major(col_major, n, m).unwrap();
    let dist = kl_self_1d(&data, &argvals, 1e-10);
    for i in 0..n {
        for j in 0..n {
            assert!(
                (dist[(i, j)] - dist[(j, i)]).abs() < 1e-10,
                "KL distance should be symmetric at ({i},{j})"
            );
        }
    }
}

#[test]
fn test_kl_nonnegative() {
    let m = 20;
    let argvals: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
    let n = 5;
    let mut col_major = vec![0.0; n * m];
    for i in 0..n {
        for j in 0..m {
            col_major[i + j * n] = (2.0 * PI * argvals[j] * (i as f64 + 1.0)).cos().abs() + 0.05;
        }
    }
    let data = FdMatrix::from_column_major(col_major, n, m).unwrap();
    let dist = kl_self_1d(&data, &argvals, 1e-10);
    for i in 0..n {
        for j in 0..n {
            assert!(
                dist[(i, j)] >= -1e-12,
                "KL divergence should be non-negative, got {} at ({i},{j})",
                dist[(i, j)]
            );
        }
    }
}

#[test]
fn test_kl_epsilon_handles_zeros() {
    let m = 10;
    let argvals: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
    let n = 3;
    let mut col_major = vec![0.0; n * m];
    for i in 0..n {
        for j in 0..m {
            col_major[i + j * n] = if j % (i + 2) == 0 { 0.0 } else { 1.0 };
        }
    }
    let data = FdMatrix::from_column_major(col_major, n, m).unwrap();
    let dist = kl_self_1d(&data, &argvals, 1e-10);
    for i in 0..n {
        for j in 0..n {
            assert!(
                dist[(i, j)].is_finite(),
                "KL with epsilon should produce finite values at ({i},{j})"
            );
            assert!(
                dist[(i, j)] >= -1e-12,
                "KL with epsilon should be non-negative at ({i},{j})"
            );
        }
    }
}

#[test]
fn test_kl_cross_dimensions() {
    let m = 15;
    let argvals: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
    let n1 = 3;
    let n2 = 5;
    let data1 = FdMatrix::from_column_major(
        (0..(n1 * m))
            .map(|i| (i as f64 * 0.1).sin().abs() + 0.01)
            .collect(),
        n1,
        m,
    )
    .unwrap();
    let data2 = FdMatrix::from_column_major(
        (0..(n2 * m))
            .map(|i| (i as f64 * 0.2).cos().abs() + 0.01)
            .collect(),
        n2,
        m,
    )
    .unwrap();
    let dist = kl_cross_1d(&data1, &data2, &argvals, 1e-10);
    assert_eq!(dist.nrows(), n1);
    assert_eq!(dist.ncols(), n2);
    for i in 0..n1 {
        for j in 0..n2 {
            assert!(
                dist[(i, j)].is_finite(),
                "KL cross distance should be finite at ({i},{j})"
            );
            assert!(
                dist[(i, j)] >= -1e-12,
                "KL cross distance should be non-negative at ({i},{j})"
            );
        }
    }
}

#[test]
fn test_kl_known_distributions() {
    let m = 101;
    let argvals: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
    let mut col_major = vec![0.0; 2 * m];
    for j in 0..m {
        let t = argvals[j];
        col_major[j * 2] = 0.5 + t;
        col_major[1 + j * 2] = 1.5 - t;
    }
    let data = FdMatrix::from_column_major(col_major, 2, m).unwrap();
    let dist = kl_self_1d(&data, &argvals, 1e-12);
    assert!(
        dist[(0, 1)] > 0.0,
        "KL between different distributions should be positive, got {}",
        dist[(0, 1)]
    );
    assert!(dist[(0, 1)].is_finite());
    assert!(dist[(0, 0)].abs() < 1e-10);
    assert!((dist[(0, 1)] - dist[(1, 0)]).abs() < 1e-10);
}

#[test]
fn test_kl_empty_input() {
    let empty = FdMatrix::zeros(0, 0);
    assert!(kl_self_1d(&empty, &[], 1e-10).is_empty());
    assert!(kl_cross_1d(&empty, &empty, &[], 1e-10).is_empty());
}

#[test]
fn test_kl_cross_self_consistent() {
    let m = 20;
    let argvals: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
    let n = 4;
    let mut col_major = vec![0.0; n * m];
    for i in 0..n {
        for j in 0..m {
            col_major[i + j * n] = (2.0 * PI * argvals[j] * (i as f64 + 1.0)).sin().abs() + 0.1;
        }
    }
    let data = FdMatrix::from_column_major(col_major, n, m).unwrap();
    let cross = kl_cross_1d(&data, &data, &argvals, 1e-10);
    for i in 0..n {
        assert!(
            cross[(i, i)].abs() < 1e-10,
            "Cross-self diagonal should be ~0, got {} at ({i},{i})",
            cross[(i, i)]
        );
    }
}

// ---------------------------------------------------------------------------
// PCA-based semimetric tests
// ---------------------------------------------------------------------------

#[test]
fn test_pca_self_identical_zero() {
    let n = 5;
    let m = 20;
    let argvals = uniform_grid(m);
    let mut flat = vec![0.0; n * m];
    for i in 0..n {
        for j in 0..m {
            flat[i + j * n] = (2.0 * PI * argvals[j] * (i as f64 + 1.0)).sin();
        }
    }
    let data = FdMatrix::from_column_major(flat, n, m).unwrap();
    let dist = pca_self_1d(&data, 2).unwrap();
    assert_eq!(dist.shape(), (n, n));
    for i in 0..n {
        assert!(
            dist[(i, i)].abs() < 1e-10,
            "PCA self-distance should be zero on diagonal, got {}",
            dist[(i, i)]
        );
    }
}

#[test]
fn test_pca_self_symmetric() {
    let n = 4;
    let m = 15;
    let data = crate::test_helpers::sin_matrix(n, m, 0.1);
    let dist = pca_self_1d(&data, 2).unwrap();
    for i in 0..n {
        for j in 0..n {
            assert!(
                (dist[(i, j)] - dist[(j, i)]).abs() < 1e-10,
                "PCA distance should be symmetric"
            );
        }
    }
}

#[test]
fn test_pca_self_ncomp_zero_error() {
    let data = FdMatrix::from_column_major(vec![1.0; 20], 2, 10).unwrap();
    assert!(pca_self_1d(&data, 0).is_err());
}

#[test]
fn test_pca_self_ncomp_too_large_error() {
    let data = FdMatrix::from_column_major(vec![1.0; 20], 2, 10).unwrap();
    assert!(pca_self_1d(&data, 3).is_err());
}

#[test]
fn test_pca_self_too_few_rows_error() {
    let data = FdMatrix::from_column_major(vec![1.0; 10], 1, 10).unwrap();
    assert!(pca_self_1d(&data, 1).is_err());
}

#[test]
fn test_pca_cross_dimensions() {
    let n1 = 3;
    let n2 = 4;
    let m = 20;
    let data1 = FdMatrix::from_column_major(
        (0..(n1 * m)).map(|i| (i as f64 * 0.1).sin()).collect(),
        n1,
        m,
    )
    .unwrap();
    let data2 = FdMatrix::from_column_major(
        (0..(n2 * m)).map(|i| (i as f64 * 0.2).cos()).collect(),
        n2,
        m,
    )
    .unwrap();
    let dist = pca_cross_1d(&data1, &data2, 2).unwrap();
    assert_eq!(dist.nrows(), n1);
    assert_eq!(dist.ncols(), n2);
}

#[test]
fn test_pca_cross_self_consistent() {
    let n = 5;
    let m = 20;
    let data = crate::test_helpers::sin_matrix(n, m, 0.1);
    let self_dist = pca_self_1d(&data, 2).unwrap();
    let cross_dist = pca_cross_1d(&data, &data, 2).unwrap();
    for i in 0..n {
        assert!(
            cross_dist[(i, i)].abs() < 1e-8,
            "PCA cross-self diagonal should be ~0, got {}",
            cross_dist[(i, i)]
        );
    }
    for i in 0..n {
        for j in (i + 1)..n {
            assert!(
                (self_dist[(i, j)] - cross_dist[(i, j)]).abs() < 1e-8,
                "PCA cross(data,data) should match self at ({i},{j})"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Derivative-based semimetric tests
// ---------------------------------------------------------------------------

#[test]
fn test_deriv_self_identical_zero() {
    let n = 4;
    let m = 20;
    let argvals = uniform_grid(m);
    let mut flat = vec![0.0; n * m];
    for i in 0..n {
        for j in 0..m {
            flat[i + j * n] = (2.0 * PI * argvals[j] * (i as f64 + 1.0)).sin();
        }
    }
    let data = FdMatrix::from_column_major(flat, n, m).unwrap();
    let dist = deriv_self_1d(&data, &argvals, 1, &[]);
    assert_eq!(dist.shape(), (n, n));
    for i in 0..n {
        assert!(
            dist[(i, i)].abs() < 1e-10,
            "Derivative self-distance should be zero on diagonal, got {}",
            dist[(i, i)]
        );
    }
}

#[test]
fn test_deriv_self_symmetric() {
    let n = 4;
    let m = 20;
    let argvals = uniform_grid(m);
    let data = crate::test_helpers::sin_matrix(n, m, 0.1);
    let dist = deriv_self_1d(&data, &argvals, 1, &[]);
    for i in 0..n {
        for j in 0..n {
            assert!(
                (dist[(i, j)] - dist[(j, i)]).abs() < 1e-10,
                "Derivative distance should be symmetric"
            );
        }
    }
}

#[test]
fn test_deriv_self_second_derivative() {
    let n = 3;
    let m = 30;
    let argvals = uniform_grid(m);
    let data = crate::test_helpers::sin_matrix(n, m, 0.1);
    let dist = deriv_self_1d(&data, &argvals, 2, &[]);
    assert_eq!(dist.shape(), (n, n));
    for i in 0..n {
        assert!(
            dist[(i, i)].abs() < 1e-10,
            "Second derivative self-distance should be zero"
        );
    }
}

#[test]
fn test_deriv_cross_dimensions() {
    let n1 = 3;
    let n2 = 4;
    let m = 20;
    let argvals = uniform_grid(m);
    let data1 = FdMatrix::from_column_major(
        (0..(n1 * m)).map(|i| (i as f64 * 0.1).sin()).collect(),
        n1,
        m,
    )
    .unwrap();
    let data2 = FdMatrix::from_column_major(
        (0..(n2 * m)).map(|i| (i as f64 * 0.2).cos()).collect(),
        n2,
        m,
    )
    .unwrap();
    let dist = deriv_cross_1d(&data1, &data2, &argvals, 1, &[]);
    assert_eq!(dist.nrows(), n1);
    assert_eq!(dist.ncols(), n2);
}

#[test]
fn test_deriv_empty() {
    let empty = FdMatrix::zeros(0, 0);
    assert!(deriv_self_1d(&empty, &[], 1, &[]).is_empty());
    assert!(deriv_cross_1d(&empty, &empty, &[], 1, &[]).is_empty());
}

// ---------------------------------------------------------------------------
// Basis coefficient semimetric tests
// ---------------------------------------------------------------------------

#[test]
fn test_basis_coef_self_identical_zero() {
    let n = 4;
    let m = 20;
    let argvals = uniform_grid(m);
    let mut flat = vec![0.0; n * m];
    for i in 0..n {
        for j in 0..m {
            flat[i + j * n] = (2.0 * PI * argvals[j] * (i as f64 + 1.0)).sin();
        }
    }
    let data = FdMatrix::from_column_major(flat, n, m).unwrap();
    let dist = basis_coef_self_1d(
        &data,
        &argvals,
        7,
        crate::basis::ProjectionBasisType::Fourier,
    );
    assert_eq!(dist.shape(), (n, n));
    for i in 0..n {
        assert!(
            dist[(i, i)].abs() < 1e-10,
            "Basis coef self-distance should be zero on diagonal, got {}",
            dist[(i, i)]
        );
    }
}

#[test]
fn test_basis_coef_self_symmetric() {
    let n = 4;
    let m = 20;
    let argvals = uniform_grid(m);
    let data = crate::test_helpers::sin_matrix(n, m, 0.1);
    let dist = basis_coef_self_1d(
        &data,
        &argvals,
        7,
        crate::basis::ProjectionBasisType::Fourier,
    );
    for i in 0..n {
        for j in 0..n {
            assert!(
                (dist[(i, j)] - dist[(j, i)]).abs() < 1e-10,
                "Basis coef distance should be symmetric"
            );
        }
    }
}

#[test]
fn test_basis_coef_cross_dimensions() {
    let n1 = 3;
    let n2 = 4;
    let m = 20;
    let argvals = uniform_grid(m);
    let data1 = FdMatrix::from_column_major(
        (0..(n1 * m)).map(|i| (i as f64 * 0.1).sin()).collect(),
        n1,
        m,
    )
    .unwrap();
    let data2 = FdMatrix::from_column_major(
        (0..(n2 * m)).map(|i| (i as f64 * 0.2).cos()).collect(),
        n2,
        m,
    )
    .unwrap();
    let dist = basis_coef_cross_1d(
        &data1,
        &data2,
        &argvals,
        7,
        crate::basis::ProjectionBasisType::Fourier,
    );
    assert_eq!(dist.nrows(), n1);
    assert_eq!(dist.ncols(), n2);
}

#[test]
fn test_basis_coef_bspline() {
    let n = 3;
    let m = 20;
    let argvals = uniform_grid(m);
    let data = crate::test_helpers::sin_matrix(n, m, 0.1);
    let dist = basis_coef_self_1d(
        &data,
        &argvals,
        7,
        crate::basis::ProjectionBasisType::Bspline,
    );
    assert_eq!(dist.shape(), (n, n));
    for i in 0..n {
        assert!(
            dist[(i, i)].abs() < 1e-10,
            "Bspline basis coef self-distance should be zero"
        );
    }
}

#[test]
fn test_basis_coef_empty() {
    let empty = FdMatrix::zeros(0, 0);
    assert!(
        basis_coef_self_1d(&empty, &[], 7, crate::basis::ProjectionBasisType::Fourier).is_empty()
    );
    assert!(basis_coef_cross_1d(
        &empty,
        &empty,
        &[],
        7,
        crate::basis::ProjectionBasisType::Fourier
    )
    .is_empty());
}

// ── GH #113: p = ∞ is the sup distance, invalid p is rejected ──

/// Rows 0, constant 3 and 0.5·sin(2πt) on a 101-point grid (the issue repro).
fn issue_113_data() -> (FdMatrix, Vec<f64>) {
    let m = 101;
    let t: Vec<f64> = (0..m).map(|j| j as f64 / (m - 1) as f64).collect();
    let mut v = vec![0.0; 3 * m];
    for j in 0..m {
        v[1 + 3 * j] = 3.0;
        v[2 + 3 * j] = 0.5 * (2.0 * PI * t[j]).sin();
    }
    (FdMatrix::from_column_major(v, 3, m).unwrap(), t)
}

/// Pseudo-random, non-degenerate data (n × m) for the bit-identity checks.
fn issue_113_rand(n: usize, m: usize, seed: f64) -> FdMatrix {
    FdMatrix::from_column_major(
        (0..n * m)
            .map(|k| ((k as f64 + seed) * 12.9898).sin() * 43.758_545_3 % 2.0)
            .collect(),
        n,
        m,
    )
    .unwrap()
}

/// The generic-p branch of `lp_weighted_distance` exactly as it was before GH #113
/// (p = 2 and p = 1 have their own unchanged branches).
fn old_lp_distance(a: &FdMatrix, i: usize, b: &FdMatrix, j: usize, w: &[f64], p: f64) -> f64 {
    let m = a.ncols();
    if (p - 2.0).abs() < 1e-14 {
        let mut sum = 0.0;
        for k in 0..m {
            let diff = a[(i, k)] - b[(j, k)];
            sum += diff * diff * w[k];
        }
        sum.sqrt()
    } else if (p - 1.0).abs() < 1e-14 {
        let mut sum = 0.0;
        for k in 0..m {
            sum += (a[(i, k)] - b[(j, k)]).abs() * w[k];
        }
        sum
    } else {
        let mut sum = 0.0;
        for k in 0..m {
            sum += (a[(i, k)] - b[(j, k)]).abs().powf(p) * w[k];
        }
        sum.powf(1.0 / p)
    }
}

fn hand_sup(a: &FdMatrix, i: usize, b: &FdMatrix, j: usize) -> f64 {
    (0..a.ncols())
        .map(|k| (a[(i, k)] - b[(j, k)]).abs())
        .fold(0.0, f64::max)
}

#[test]
fn test_lp_inf_is_sup_distance_issue_repro() {
    let (data, t) = issue_113_data();
    let d = lp_self(&data, LpDomain::OneD { argvals: &t }, f64::INFINITY, &[]);
    // Hand-computed: |0 − 3| = 3, max |0.5 sin(2πt)| = 0.5 (attained at t = 0.25),
    // 3 − (−0.5) = 3.5. R fda.usc 2.2.0 `metric.lp(fdata(X, t), lp = 0)` (its sup
    // metric) gives the same matrix [[0, 3, 0.5], [3, 0, 3.5], [0.5, 3.5, 0]].
    let expected = [[0.0, 3.0, 0.5], [3.0, 0.0, 3.5], [0.5, 3.5, 0.0]];
    for i in 0..3 {
        for j in 0..3 {
            assert_eq!(d[(i, j)], expected[i][j], "({i},{j})");
            assert_eq!(d[(i, j)], hand_sup(&data, i, &data, j));
        }
    }
}

#[test]
fn test_lp_inf_matches_max_abs_1d_2d_cross_and_ignores_weights() {
    let m1 = 6;
    let m2 = 7;
    let s = uniform_grid(m1);
    let t = uniform_grid(m2);
    let a = issue_113_rand(5, m1 * m2, 0.3);
    let b = issue_113_rand(4, m1 * m2, 9.1);
    let uw: Vec<f64> = (0..m1 * m2).map(|k| 0.5 + k as f64).collect();
    let d2 = LpDomain::TwoD {
        argvals_s: &s,
        argvals_t: &t,
    };
    let g1 = uniform_grid(m1 * m2);
    let d1 = LpDomain::OneD { argvals: &g1 };
    for dom in [d1, d2] {
        let selfd = lp_self(&a, dom.clone(), f64::INFINITY, &[]);
        let selfw = lp_self(&a, dom.clone(), f64::INFINITY, &uw);
        let cross = lp_cross(&a, &b, dom.clone(), f64::INFINITY, &uw);
        for i in 0..5 {
            assert_eq!(selfd[(i, i)], 0.0);
            for j in 0..5 {
                assert_eq!(selfd[(i, j)], hand_sup(&a, i, &a, j));
                assert_eq!(selfd[(i, j)].to_bits(), selfd[(j, i)].to_bits());
                assert_eq!(selfw[(i, j)].to_bits(), selfd[(i, j)].to_bits());
            }
            for j in 0..4 {
                assert_eq!(cross[(i, j)], hand_sup(&a, i, &b, j));
            }
        }
        // Triangle inequality holds for the sup metric.
        for i in 0..5 {
            for j in 0..5 {
                for k in 0..5 {
                    assert!(selfd[(i, j)] <= selfd[(i, k)] + selfd[(k, j)] + 1e-15);
                }
            }
        }
    }
}

#[test]
fn test_lp_inf_propagates_nan() {
    let m = 5;
    let t = uniform_grid(m);
    let mut v = vec![1.0; 2 * m];
    v[4] = f64::NAN; // row 0, column 2
    let data = FdMatrix::from_column_major(v, 2, m).unwrap();
    let d = lp_self(&data, LpDomain::OneD { argvals: &t }, f64::INFINITY, &[]);
    assert!(d[(0, 1)].is_nan());
}

/// Asserts `lp_self` / `lp_cross` and their `try_*` variants are bit-identical
/// to the pre-#113 reference distance for 6 self curves and 3 cross curves.
fn assert_lp_matches_old(
    a: &FdMatrix,
    b: &FdMatrix,
    dom: LpDomain<'_>,
    w: &[f64],
    p: f64,
    user: &[f64],
) {
    let selfd = lp_self(a, dom.clone(), p, user);
    let cross = lp_cross(a, b, dom.clone(), p, user);
    let try_self = try_lp_self(a, dom.clone(), p, user).unwrap();
    let try_cross = try_lp_cross(a, b, dom, p, user).unwrap();
    for i in 0..6 {
        assert_eq!(selfd[(i, i)], 0.0);
        for j in 0..6 {
            if i != j {
                let old = old_lp_distance(a, i.min(j), a, i.max(j), w, p);
                assert_eq!(selfd[(i, j)].to_bits(), old.to_bits(), "p={p}");
            }
            assert_eq!(try_self[(i, j)].to_bits(), selfd[(i, j)].to_bits());
        }
        for j in 0..3 {
            let old = old_lp_distance(a, i, b, j, w, p);
            assert_eq!(cross[(i, j)].to_bits(), old.to_bits(), "p={p}");
            assert_eq!(try_cross[(i, j)].to_bits(), cross[(i, j)].to_bits());
        }
    }
}

#[test]
fn test_lp_finite_p_bit_identical_to_pre_issue_113() {
    let m1 = 5;
    let m2 = 6;
    let s = uniform_grid(m1);
    let tt = uniform_grid(m2);
    let t: Vec<f64> = (0..m1 * m2)
        .map(|k| (k as f64 / (m1 * m2 - 1) as f64).powf(1.3))
        .collect();
    let a = issue_113_rand(6, m1 * m2, 1.7);
    let b = issue_113_rand(3, m1 * m2, 4.2);
    let uw: Vec<f64> = (0..m1 * m2).map(|k| 1.0 + 0.1 * k as f64).collect();
    for &p in &[0.5, 1.0, 1.5, 2.0, 3.0, 7.3] {
        for user in [&[][..], &uw[..]] {
            let w1 = merge_weights(crate::helpers::simpsons_weights(&t), user);
            let w2 = merge_weights(crate::helpers::simpsons_weights_2d(&s, &tt), user);
            let doms = [
                (LpDomain::OneD { argvals: &t }, &w1),
                (
                    LpDomain::TwoD {
                        argvals_s: &s,
                        argvals_t: &tt,
                    },
                    &w2,
                ),
            ];
            for (dom, w) in doms {
                assert_lp_matches_old(&a, &b, dom, w, p, user);
            }
        }
    }
}

#[test]
fn test_lp_invalid_p_nan_and_try_errors() {
    let (data, t) = issue_113_data();
    let s = uniform_grid(1);
    for &p in &[0.0, -0.0, -1.0, f64::NEG_INFINITY, f64::NAN] {
        let d = lp_self(&data, LpDomain::OneD { argvals: &t }, p, &[]);
        assert_eq!(d.shape(), (3, 3));
        assert!(d.as_slice().iter().all(|v| v.is_nan()), "p={p}");
        let c = lp_cross(&data, &data, LpDomain::OneD { argvals: &t }, p, &[]);
        assert_eq!(c.shape(), (3, 3));
        assert!(c.as_slice().iter().all(|v| v.is_nan()), "p={p}");
        let d2 = lp_self(
            &data,
            LpDomain::TwoD {
                argvals_s: &t,
                argvals_t: &s,
            },
            p,
            &[],
        );
        assert!(d2.as_slice().iter().all(|v| v.is_nan()), "p={p}");
        for r in [
            try_lp_self(&data, LpDomain::OneD { argvals: &t }, p, &[]),
            try_lp_cross(&data, &data, LpDomain::OneD { argvals: &t }, p, &[]),
        ] {
            assert!(
                matches!(
                    r,
                    Err(crate::FdarError::InvalidParameter { parameter: "p", .. })
                ),
                "p={p}"
            );
        }
    }
    // Grid mismatch is a dimension error in the fallible variants.
    assert!(matches!(
        try_lp_self(&data, LpDomain::OneD { argvals: &t[..50] }, 2.0, &[]),
        Err(crate::FdarError::InvalidDimension { .. })
    ));
    let narrow = FdMatrix::zeros(2, 50);
    assert!(matches!(
        try_lp_cross(&data, &narrow, LpDomain::OneD { argvals: &t }, 2.0, &[]),
        Err(crate::FdarError::InvalidDimension { .. })
    ));
    // p = ∞ through the fallible variant equals the infallible one.
    let ok = try_lp_self(&data, LpDomain::OneD { argvals: &t }, f64::INFINITY, &[]).unwrap();
    assert_eq!(ok[(1, 2)], 3.5);
}
