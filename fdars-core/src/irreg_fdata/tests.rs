use super::*;

fn make_ifd(offsets: Vec<usize>, argvals: Vec<f64>, values: Vec<f64>) -> IrregFdata {
    let range_min = argvals.iter().cloned().fold(f64::INFINITY, f64::min);
    let range_max = argvals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    IrregFdata::from_flat(offsets, argvals, values, [range_min, range_max]).unwrap()
}

#[test]
fn test_from_lists() {
    let argvals_list = vec![vec![0.0, 0.5, 1.0], vec![0.0, 1.0]];
    let values_list = vec![vec![1.0, 2.0, 3.0], vec![1.0, 3.0]];

    let ifd = IrregFdata::from_lists(&argvals_list, &values_list);

    assert_eq!(ifd.n_obs(), 2);
    assert_eq!(ifd.n_points(0), 3);
    assert_eq!(ifd.n_points(1), 2);
    assert_eq!(ifd.total_points(), 5);
}

#[test]
fn test_get_obs() {
    let argvals_list = vec![vec![0.0, 0.5, 1.0], vec![0.0, 1.0]];
    let values_list = vec![vec![1.0, 2.0, 3.0], vec![1.0, 3.0]];

    let ifd = IrregFdata::from_lists(&argvals_list, &values_list);

    let (t0, x0) = ifd.get_obs(0);
    assert_eq!(t0, &[0.0, 0.5, 1.0]);
    assert_eq!(x0, &[1.0, 2.0, 3.0]);

    let (t1, x1) = ifd.get_obs(1);
    assert_eq!(t1, &[0.0, 1.0]);
    assert_eq!(x1, &[1.0, 3.0]);
}

#[test]
fn test_integrate_irreg() {
    // Integrate constant function = 1 over [0, 1]
    let ifd = make_ifd(
        vec![0, 3, 6],
        vec![0.0, 0.5, 1.0, 0.0, 0.5, 1.0],
        vec![1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
    );

    let integrals = integrate_irreg(&ifd);

    assert!((integrals[0] - 1.0).abs() < 1e-10);
    assert!((integrals[1] - 2.0).abs() < 1e-10);
}

#[test]
fn test_norm_lp_irreg() {
    // L2 norm of constant function = c is c (on \[0,1\])
    let ifd = make_ifd(vec![0, 3], vec![0.0, 0.5, 1.0], vec![2.0, 2.0, 2.0]);

    let norms = norm_lp_irreg(&ifd, 2.0);

    assert!((norms[0] - 2.0).abs() < 1e-10);
}

#[test]
fn test_linear_interp() {
    let t = vec![0.0, 1.0, 2.0];
    let x = vec![0.0, 2.0, 4.0];

    assert!((linear_interp(&t, &x, 0.5) - 1.0).abs() < 1e-10);
    assert!((linear_interp(&t, &x, 1.5) - 3.0).abs() < 1e-10);
}

#[test]
fn test_mean_irreg() {
    // Two identical curves should give exact mean
    let ifd = make_ifd(
        vec![0, 3, 6],
        vec![0.0, 0.5, 1.0, 0.0, 0.5, 1.0],
        vec![0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
    );

    let target = vec![0.0, 0.5, 1.0];
    let mean = mean_irreg(&ifd, &target, 0.5, KernelType::Gaussian);

    // Mean should be close to the common values
    assert!((mean[1] - 1.0).abs() < 0.3);
}

// ========================================================================
// Tests for from_flat and accessors
// ========================================================================

#[test]
fn test_from_flat() {
    let offsets = vec![0, 3, 5, 10];
    let argvals = vec![0.0, 0.5, 1.0, 0.0, 1.0, 0.0, 0.2, 0.4, 0.6, 0.8];
    let values = vec![1.0, 2.0, 3.0, 1.0, 3.0, 0.0, 1.0, 2.0, 3.0, 4.0];
    let rangeval = [0.0, 1.0];

    let ifd =
        IrregFdata::from_flat(offsets.clone(), argvals.clone(), values.clone(), rangeval).unwrap();

    assert_eq!(ifd.n_obs(), 3);
    assert_eq!(ifd.offsets, offsets);
    assert_eq!(ifd.argvals, argvals);
    assert_eq!(ifd.values, values);
    assert_eq!(ifd.rangeval, rangeval);
}

#[test]
fn test_from_flat_invalid() {
    // Empty offsets
    assert!(IrregFdata::from_flat(vec![], vec![], vec![], [0.0, 1.0]).is_err());
    // Mismatched argvals/values lengths
    assert!(IrregFdata::from_flat(vec![0, 2], vec![0.0, 1.0], vec![1.0], [0.0, 1.0]).is_err());
    // Last offset doesn't match argvals length
    assert!(IrregFdata::from_flat(vec![0, 5], vec![0.0, 1.0], vec![1.0, 2.0], [0.0, 1.0]).is_err());
    // Non-monotonic offsets
    assert!(IrregFdata::from_flat(
        vec![0, 3, 1],
        vec![0.0, 1.0, 2.0],
        vec![1.0, 2.0, 3.0],
        [0.0, 2.0]
    )
    .is_err());
}

#[test]
fn test_accessors_n_obs_n_points_total() {
    let argvals_list = vec![
        vec![0.0, 0.5, 1.0],             // 3 points
        vec![0.0, 1.0],                  // 2 points
        vec![0.0, 0.25, 0.5, 0.75, 1.0], // 5 points
    ];
    let values_list = vec![
        vec![1.0, 2.0, 3.0],
        vec![1.0, 3.0],
        vec![0.0, 1.0, 2.0, 3.0, 4.0],
    ];

    let ifd = IrregFdata::from_lists(&argvals_list, &values_list);

    // Test n_obs
    assert_eq!(ifd.n_obs(), 3);

    // Test n_points for each curve
    assert_eq!(ifd.n_points(0), 3);
    assert_eq!(ifd.n_points(1), 2);
    assert_eq!(ifd.n_points(2), 5);

    // Test total_points
    assert_eq!(ifd.total_points(), 10);
}

#[test]
fn test_obs_counts() {
    let argvals_list = vec![
        vec![0.0, 0.5, 1.0],             // 3 points
        vec![0.0, 1.0],                  // 2 points
        vec![0.0, 0.25, 0.5, 0.75, 1.0], // 5 points
    ];
    let values_list = vec![
        vec![1.0, 2.0, 3.0],
        vec![1.0, 3.0],
        vec![0.0, 1.0, 2.0, 3.0, 4.0],
    ];

    let ifd = IrregFdata::from_lists(&argvals_list, &values_list);
    let counts = ifd.obs_counts();

    assert_eq!(counts, vec![3, 2, 5]);
}

#[test]
fn test_min_max_obs() {
    let argvals_list = vec![
        vec![0.0, 0.5, 1.0],             // 3 points
        vec![0.0, 1.0],                  // 2 points
        vec![0.0, 0.25, 0.5, 0.75, 1.0], // 5 points
    ];
    let values_list = vec![
        vec![1.0, 2.0, 3.0],
        vec![1.0, 3.0],
        vec![0.0, 1.0, 2.0, 3.0, 4.0],
    ];

    let ifd = IrregFdata::from_lists(&argvals_list, &values_list);

    assert_eq!(ifd.min_obs(), 2);
    assert_eq!(ifd.max_obs(), 5);
}

#[test]
fn test_min_max_obs_empty() {
    let ifd = IrregFdata::from_lists(&[], &[]);
    assert_eq!(ifd.min_obs(), 0);
    assert_eq!(ifd.max_obs(), 0);
}

// ========================================================================
// Tests for cov_irreg
// ========================================================================

#[test]
fn test_cov_irreg_identical_curves() {
    // Two identical curves should have zero covariance (no variability)
    let ifd = make_ifd(
        vec![0, 5, 10],
        vec![0.0, 0.25, 0.5, 0.75, 1.0, 0.0, 0.25, 0.5, 0.75, 1.0],
        vec![1.0, 2.0, 3.0, 2.0, 1.0, 1.0, 2.0, 3.0, 2.0, 1.0],
    );

    let grid = vec![0.25, 0.5, 0.75];
    let cov = cov_irreg(&ifd, &grid, &grid, 0.3);

    // Covariance should be close to 0 (identical curves)
    assert_eq!(cov.nrows(), 3);
    assert_eq!(cov.ncols(), 3);
    // Diagonal should be variance (close to 0 for identical curves)
    for i in 0..3 {
        assert!(
            cov[(i, i)].abs() < 0.5,
            "Diagonal cov[{},{}] = {} should be near 0",
            i,
            i,
            cov[(i, i)]
        );
    }
}

#[test]
fn test_cov_irreg_symmetry() {
    // Covariance matrix should be symmetric
    let ifd = make_ifd(
        vec![0, 5, 10, 15],
        vec![
            0.0, 0.25, 0.5, 0.75, 1.0, 0.0, 0.25, 0.5, 0.75, 1.0, 0.0, 0.25, 0.5, 0.75, 1.0,
        ],
        vec![
            1.0, 2.0, 3.0, 2.0, 1.0, 0.0, 1.0, 4.0, 1.0, 0.0, 2.0, 3.0, 2.0, 3.0, 2.0,
        ],
    );

    let grid = vec![0.25, 0.5, 0.75];
    let cov = cov_irreg(&ifd, &grid, &grid, 0.3);

    // Check symmetry: cov[i,j] = cov[j,i]
    for i in 0..3 {
        for j in 0..3 {
            assert!(
                (cov[(i, j)] - cov[(j, i)]).abs() < 1e-10,
                "Cov[{},{}] = {} != Cov[{},{}] = {}",
                i,
                j,
                cov[(i, j)],
                j,
                i,
                cov[(j, i)]
            );
        }
    }
}

#[test]
fn test_cov_irreg_diagonal_positive() {
    // Diagonal (variances) should be non-negative
    let ifd = make_ifd(
        vec![0, 5, 10, 15],
        vec![
            0.0, 0.25, 0.5, 0.75, 1.0, 0.0, 0.25, 0.5, 0.75, 1.0, 0.0, 0.25, 0.5, 0.75, 1.0,
        ],
        vec![
            1.0, 2.0, 3.0, 2.0, 1.0, 0.0, 1.0, 4.0, 1.0, 0.0, 2.0, 3.0, 2.0, 3.0, 2.0,
        ],
    );

    let grid = vec![0.25, 0.5, 0.75];
    let cov = cov_irreg(&ifd, &grid, &grid, 0.3);

    for i in 0..3 {
        assert!(
            cov[(i, i)] >= -1e-10,
            "Variance at {} should be non-negative: {}",
            i,
            cov[(i, i)]
        );
    }
}

#[test]
fn test_cov_irreg_different_grids() {
    let ifd = make_ifd(
        vec![0, 5, 10],
        vec![0.0, 0.25, 0.5, 0.75, 1.0, 0.0, 0.25, 0.5, 0.75, 1.0],
        vec![1.0, 2.0, 3.0, 2.0, 1.0, 0.0, 1.0, 2.0, 1.0, 0.0],
    );

    let s_grid = vec![0.25, 0.5];
    let t_grid = vec![0.5, 0.75];
    let cov = cov_irreg(&ifd, &s_grid, &t_grid, 0.3);

    // Should produce a 2x2 matrix
    assert_eq!(cov.nrows(), 2);
    assert_eq!(cov.ncols(), 2);
}

// ========================================================================
// Tests for metric_lp_irreg
// ========================================================================

#[test]
fn test_metric_lp_irreg_self_distance_zero() {
    // Distance to self should be 0
    let ifd = make_ifd(
        vec![0, 5, 10],
        vec![0.0, 0.25, 0.5, 0.75, 1.0, 0.0, 0.25, 0.5, 0.75, 1.0],
        vec![1.0, 2.0, 3.0, 2.0, 1.0, 0.0, 1.0, 2.0, 1.0, 0.0],
    );

    let dist = metric_lp_irreg(&ifd, 2.0);

    // Diagonal should be 0
    let n = 2;
    for i in 0..n {
        assert!(
            dist[(i, i)].abs() < 1e-10,
            "Self-distance d[{},{}] = {} should be 0",
            i,
            i,
            dist[(i, i)]
        );
    }
}

#[test]
fn test_metric_lp_irreg_symmetry() {
    // Distance matrix should be symmetric
    let ifd = make_ifd(
        vec![0, 5, 10, 15],
        vec![
            0.0, 0.25, 0.5, 0.75, 1.0, 0.0, 0.25, 0.5, 0.75, 1.0, 0.0, 0.25, 0.5, 0.75, 1.0,
        ],
        vec![
            1.0, 2.0, 3.0, 2.0, 1.0, 0.0, 1.0, 2.0, 1.0, 0.0, 2.0, 3.0, 4.0, 3.0, 2.0,
        ],
    );

    let dist = metric_lp_irreg(&ifd, 2.0);
    let n = 3;

    for i in 0..n {
        for j in 0..n {
            assert!(
                (dist[(i, j)] - dist[(j, i)]).abs() < 1e-10,
                "Dist[{},{}] = {} != Dist[{},{}] = {}",
                i,
                j,
                dist[(i, j)],
                j,
                i,
                dist[(j, i)]
            );
        }
    }
}

#[test]
fn test_metric_lp_irreg_triangle_inequality() {
    // Triangle inequality: d(a,c) <= d(a,b) + d(b,c)
    let ifd = make_ifd(
        vec![0, 5, 10, 15],
        vec![
            0.0, 0.25, 0.5, 0.75, 1.0, 0.0, 0.25, 0.5, 0.75, 1.0, 0.0, 0.25, 0.5, 0.75, 1.0,
        ],
        vec![
            0.0, 0.0, 0.0, 0.0, 0.0, // curve a
            1.0, 1.0, 1.0, 1.0, 1.0, // curve b
            2.0, 2.0, 2.0, 2.0, 2.0, // curve c
        ],
    );

    let dist = metric_lp_irreg(&ifd, 2.0);

    // d(a,c) <= d(a,b) + d(b,c)
    let d_ac = dist[(0, 2)];
    let d_ab = dist[(0, 1)];
    let d_bc = dist[(1, 2)];

    assert!(
        d_ac <= d_ab + d_bc + 1e-10,
        "Triangle inequality violated: {} > {} + {}",
        d_ac,
        d_ab,
        d_bc
    );
}

// ========================================================================
// Tests for to_regular_grid
// ========================================================================

#[test]
fn test_to_regular_grid_basic() {
    let ifd = make_ifd(
        vec![0, 5],
        vec![0.0, 0.25, 0.5, 0.75, 1.0],
        vec![0.0, 1.0, 2.0, 3.0, 4.0],
    );

    let grid = vec![0.0, 0.5, 1.0];
    let result = to_regular_grid(&ifd, &grid);

    // Should produce 1 curve x 3 points
    assert_eq!(result.nrows(), 1);
    assert_eq!(result.ncols(), 3);

    // Check interpolated values
    assert!(
        (result[(0, 0)] - 0.0).abs() < 1e-10,
        "At t=0: {}",
        result[(0, 0)]
    );
    assert!(
        (result[(0, 1)] - 2.0).abs() < 1e-10,
        "At t=0.5: {}",
        result[(0, 1)]
    );
    assert!(
        (result[(0, 2)] - 4.0).abs() < 1e-10,
        "At t=1: {}",
        result[(0, 2)]
    );
}

#[test]
fn test_to_regular_grid_multiple_curves() {
    let ifd = make_ifd(
        vec![0, 5, 10],
        vec![0.0, 0.25, 0.5, 0.75, 1.0, 0.0, 0.25, 0.5, 0.75, 1.0],
        vec![
            0.0, 1.0, 2.0, 3.0, 4.0, // Linear: y = 4t
            4.0, 3.0, 2.0, 1.0, 0.0, // Linear: y = 4 - 4t
        ],
    );

    let grid = vec![0.0, 0.5, 1.0];
    let result = to_regular_grid(&ifd, &grid);

    // Should produce 2 curves x 3 points
    assert_eq!(result.nrows(), 2);
    assert_eq!(result.ncols(), 3);

    // Curve 0 at t=0.5 should be 2.0
    assert!((result[(0, 1)] - 2.0).abs() < 1e-10);
    // Curve 1 at t=0.5 should be 2.0
    assert!((result[(1, 1)] - 2.0).abs() < 1e-10);
}

#[test]
fn test_to_regular_grid_boundary_nan() {
    let ifd = make_ifd(
        vec![0, 3],
        vec![0.2, 0.5, 0.8], // Curve only defined on [0.2, 0.8]
        vec![1.0, 2.0, 3.0],
    );

    let grid = vec![0.0, 0.5, 1.0]; // Grid extends beyond curve range
    let result = to_regular_grid(&ifd, &grid);

    // At t=0.0 (before curve starts), should be NaN
    assert!(result[(0, 0)].is_nan(), "t=0 should be NaN");
    // At t=0.5 (within range), should be valid
    assert!(
        (result[(0, 1)] - 2.0).abs() < 1e-10,
        "t=0.5: {}",
        result[(0, 1)]
    );
    // At t=1.0 (after curve ends), should be NaN
    assert!(result[(0, 2)].is_nan(), "t=1 should be NaN");
}

#[test]
fn test_integrate_single_point_curve() {
    // Single-point curve: integral should be 0
    let ifd = make_ifd(
        vec![0, 1, 4],
        vec![0.5, 0.0, 0.5, 1.0],
        vec![1.0, 0.0, 1.0, 2.0],
    );
    let integrals = integrate_irreg(&ifd);
    assert_eq!(integrals.len(), 2);
    assert!(
        (integrals[0]).abs() < 1e-10,
        "Single-point integral should be 0"
    );
    assert!((integrals[1] - 1.0).abs() < 1e-10);
}

#[test]
fn test_norm_lp_l1() {
    // L1 norm of constant function = c is c on [0,1]
    let ifd = make_ifd(vec![0, 3], vec![0.0, 0.5, 1.0], vec![2.0, 2.0, 2.0]);
    let norms = norm_lp_irreg(&ifd, 1.0);
    assert!(
        (norms[0] - 2.0).abs() < 1e-10,
        "L1 norm of 2 = {}",
        norms[0]
    );
}

#[test]
fn test_norm_lp_general_p() {
    // L3 norm of constant function = c is c on [0,1]
    let ifd = make_ifd(vec![0, 3], vec![0.0, 0.5, 1.0], vec![3.0, 3.0, 3.0]);
    let norms = norm_lp_irreg(&ifd, 3.0);
    assert!((norms[0] - 3.0).abs() < 0.1, "L3 norm of 3 = {}", norms[0]);
}

#[test]
fn test_norm_lp_single_point() {
    // Single-point curve: norm should be 0
    let ifd = make_ifd(vec![0, 1], vec![0.5], vec![5.0]);
    let norms = norm_lp_irreg(&ifd, 2.0);
    assert!((norms[0]).abs() < 1e-10);
}

#[test]
fn test_mean_irreg_epanechnikov() {
    let ifd = make_ifd(
        vec![0, 3, 6],
        vec![0.0, 0.5, 1.0, 0.0, 0.5, 1.0],
        vec![0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
    );
    let target = vec![0.0, 0.5, 1.0];
    let mean = mean_irreg(&ifd, &target, 0.5, KernelType::Epanechnikov);
    // Mean of identical curves should match the values
    assert!(
        (mean[1] - 1.0).abs() < 0.5,
        "Epanechnikov mean at 0.5: {}",
        mean[1]
    );
}

#[test]
fn test_mean_irreg_zero_weight() {
    // Tiny bandwidth far from data -> zero weights -> NaN
    let ifd = make_ifd(vec![0, 3], vec![0.0, 0.5, 1.0], vec![1.0, 2.0, 3.0]);
    let target = vec![100.0]; // far from data
    let mean = mean_irreg(&ifd, &target, 0.001, KernelType::Epanechnikov);
    assert!(mean[0].is_nan(), "Should be NaN with zero weights");
}

#[test]
fn test_metric_lp_l1() {
    let ifd = make_ifd(
        vec![0, 5, 10],
        vec![0.0, 0.25, 0.5, 0.75, 1.0, 0.0, 0.25, 0.5, 0.75, 1.0],
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    );
    let dist = metric_lp_irreg(&ifd, 1.0);
    assert!(dist[(0, 1)] > 0.0, "L1 distance should be positive");
    assert!(
        (dist[(0, 1)] - 1.0).abs() < 1e-10,
        "L1 distance of 0 and 1: {}",
        dist[(0, 1)]
    );
}

#[test]
fn test_metric_lp_general_p() {
    let ifd = make_ifd(
        vec![0, 5, 10],
        vec![0.0, 0.25, 0.5, 0.75, 1.0, 0.0, 0.25, 0.5, 0.75, 1.0],
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    );
    let dist = metric_lp_irreg(&ifd, 3.0);
    assert!(dist[(0, 1)] > 0.0, "L3 distance should be positive");
    // L3 distance of |0-1|^3 integrated = 1, then ^(1/3) = 1
    assert!(
        (dist[(0, 1)] - 1.0).abs() < 0.1,
        "L3 distance: {}",
        dist[(0, 1)]
    );
}

#[test]
fn test_metric_lp_non_overlapping_curves() {
    // Curves on non-overlapping ranges: common_t < 2 -> NaN
    let ifd = IrregFdata::from_lists(
        &[vec![0.0, 0.5], vec![2.0, 3.0]],
        &[vec![1.0, 2.0], vec![3.0, 4.0]],
    );
    let dist = metric_lp_irreg(&ifd, 2.0);
    assert!(dist[(0, 1)].is_nan(), "Non-overlapping should give NaN");
}

#[test]
fn test_empty_from_lists() {
    let ifd = IrregFdata::from_lists(&[], &[]);
    assert_eq!(ifd.n_obs(), 0);
}

#[test]
fn test_single_point_curve() {
    let argvals = vec![vec![0.5]];
    let values = vec![vec![1.0]];
    let ifd = IrregFdata::from_lists(&argvals, &values);
    assert_eq!(ifd.n_obs(), 1);
    assert_eq!(ifd.n_points(0), 1);
    let (a, v) = ifd.get_obs(0);
    assert_eq!(a, &[0.5]);
    assert_eq!(v, &[1.0]);
}

#[test]
fn test_nan_values_irreg() {
    let argvals = vec![vec![0.0, 0.5, 1.0]];
    let values = vec![vec![1.0, f64::NAN, 3.0]];
    let ifd = IrregFdata::from_lists(&argvals, &values);
    let integrals = integrate_irreg(&ifd);
    assert_eq!(integrals.len(), 1);
    // NaN should propagate
    assert!(integrals[0].is_nan());
}

// ========================================================================
// GH #113: p = ∞ is the sup norm / distance, invalid p is rejected
// ========================================================================

fn issue_113_ifd() -> IrregFdata {
    IrregFdata::from_lists(
        &[vec![0.0, 0.5, 1.0], vec![0.0, 1.0], vec![0.2, 0.6, 0.9]],
        &[vec![0.0, 2.0, 0.0], vec![0.0, 0.0], vec![1.0, -1.0, 4.0]],
    )
}

#[test]
fn test_irreg_lp_inf_hand_computed() {
    let ifd = issue_113_ifd();
    assert_eq!(norm_lp_irreg(&ifd, f64::INFINITY), vec![2.0, 0.0, 4.0]);
    let d = metric_lp_irreg(&ifd, f64::INFINITY);
    // A vs B on [0, 1]: max |A| = 2.
    assert_eq!(d[(0, 1)], 2.0);
    // A vs C on the common range [0.2, 0.9], union grid {0.2, 0.5, 0.6, 0.9}:
    // A = (0.8, 2, 1.6, 0.4), C = (1, −0.5, −1, 4) → max |A − C| = 3.6 at t = 0.9.
    assert!((d[(0, 2)] - 3.6).abs() < 1e-12, "{}", d[(0, 2)]);
    // B vs C on [0.2, 0.9]: max |C| = 4.
    assert_eq!(d[(1, 2)], 4.0);
    for i in 0..3 {
        assert_eq!(d[(i, i)], 0.0);
        for j in 0..3 {
            assert_eq!(d[(i, j)].to_bits(), d[(j, i)].to_bits());
        }
    }
    // Independent check: dense evaluation of both interpolants over the overlap.
    let (ta, xa) = ifd.get_obs(0);
    let (tc, xc) = ifd.get_obs(2);
    let dense = (0..=7000)
        .map(|k| 0.2 + 0.7 * k as f64 / 7000.0)
        .map(|t| (linear_interp(ta, xa, t) - linear_interp(tc, xc, t)).abs())
        .fold(0.0, f64::max);
    assert!((dense - d[(0, 2)]).abs() < 1e-12);
    // A single observation has a sup norm (finite p keeps its 0 convention).
    let one = IrregFdata::from_lists(&[vec![0.3]], &[vec![-5.0]]);
    assert_eq!(norm_lp_irreg(&one, f64::INFINITY), vec![5.0]);
    assert_eq!(norm_lp_irreg(&one, 2.0), vec![0.0]);
}

/// `lp_distance_pair` exactly as before GH #113.
fn old_irreg_pair(t1: &[f64], x1: &[f64], t2: &[f64], x2: &[f64], p: f64) -> f64 {
    let mut all_t: Vec<f64> = t1.iter().chain(t2.iter()).copied().collect();
    all_t.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    all_t.dedup();
    let (t_min, t_max) = (t1[0].max(t2[0]), t1[t1.len() - 1].min(t2[t2.len() - 1]));
    let ct: Vec<f64> = all_t
        .into_iter()
        .filter(|&t| t >= t_min && t <= t_max)
        .collect();
    if ct.len() < 2 {
        return f64::NAN;
    }
    let y1: Vec<f64> = ct.iter().map(|&t| linear_interp(t1, x1, t)).collect();
    let y2: Vec<f64> = ct.iter().map(|&t| linear_interp(t2, x2, t)).collect();
    let mut integral = 0.0;
    if (p - 1.0).abs() < 1e-14 {
        for j in 1..ct.len() {
            let h = ct[j] - ct[j - 1];
            integral += 0.5 * h * ((y1[j - 1] - y2[j - 1]).abs() + (y1[j] - y2[j]).abs());
        }
        integral
    } else if (p - 2.0).abs() < 1e-14 {
        for j in 1..ct.len() {
            let h = ct[j] - ct[j - 1];
            let dl = y1[j - 1] - y2[j - 1];
            let dr = y1[j] - y2[j];
            integral += 0.5 * h * (dl * dl + dr * dr);
        }
        integral.sqrt()
    } else {
        for j in 1..ct.len() {
            let h = ct[j] - ct[j - 1];
            let vl = (y1[j - 1] - y2[j - 1]).abs().powf(p);
            let vr = (y1[j] - y2[j]).abs().powf(p);
            integral += 0.5 * h * (vl + vr);
        }
        integral.powf(1.0 / p)
    }
}

/// Pre-#113 trapezoidal Lp norm of one irregular curve (reference copy).
fn old_irreg_norm(t: &[f64], x: &[f64], p: f64) -> f64 {
    let mut s = 0.0;
    if (p - 1.0).abs() < 1e-14 {
        for j in 1..t.len() {
            s += 0.5 * (t[j] - t[j - 1]) * (x[j - 1].abs() + x[j].abs());
        }
        s
    } else if (p - 2.0).abs() < 1e-14 {
        for j in 1..t.len() {
            s += 0.5 * (t[j] - t[j - 1]) * (x[j - 1] * x[j - 1] + x[j] * x[j]);
        }
        s.sqrt()
    } else {
        for j in 1..t.len() {
            s += 0.5 * (t[j] - t[j - 1]) * (x[j - 1].abs().powf(p) + x[j].abs().powf(p));
        }
        s.powf(1.0 / p)
    }
}

/// Asserts `metric_lp_irreg` / `try_metric_lp_irreg` are bit-identical to the
/// pre-#113 pairwise computation for every pair of the 3 issue curves.
fn assert_irreg_metric_matches_old(ifd: &IrregFdata, p: f64) {
    let d = metric_lp_irreg(ifd, p);
    let dt = try_metric_lp_irreg(ifd, p).unwrap();
    for i in 0..3 {
        for j in (i + 1)..3 {
            let (ti, xi) = ifd.get_obs(i);
            let (tj, xj) = ifd.get_obs(j);
            let old = old_irreg_pair(ti, xi, tj, xj, p);
            assert_eq!(d[(i, j)].to_bits(), old.to_bits(), "p={p}");
            assert_eq!(dt[(i, j)].to_bits(), old.to_bits());
        }
    }
}

#[test]
fn test_irreg_lp_finite_p_bit_identical_to_pre_issue_113() {
    let ifd = issue_113_ifd();
    for &p in &[0.5, 1.0, 1.5, 2.0, 3.0, 7.3] {
        let norms = norm_lp_irreg(&ifd, p);
        assert_eq!(try_norm_lp_irreg(&ifd, p).unwrap(), norms);
        for (i, &nv) in norms.iter().enumerate() {
            let (t, x) = ifd.get_obs(i);
            let old = old_irreg_norm(t, x, p);
            assert_eq!(nv.to_bits(), old.to_bits(), "p={p} i={i}");
        }
        assert_irreg_metric_matches_old(&ifd, p);
    }
}

#[test]
fn test_irreg_lp_invalid_p_nan_and_try_errors() {
    let ifd = issue_113_ifd();
    for &p in &[0.0, -2.0, f64::NEG_INFINITY, f64::NAN] {
        assert!(norm_lp_irreg(&ifd, p).iter().all(|v| v.is_nan()), "p={p}");
        let d = metric_lp_irreg(&ifd, p);
        assert_eq!(d.shape(), (3, 3));
        assert!(d.as_slice().iter().all(|v| v.is_nan()), "p={p}");
        assert!(matches!(
            try_norm_lp_irreg(&ifd, p),
            Err(crate::FdarError::InvalidParameter { parameter: "p", .. })
        ));
        assert!(matches!(
            try_metric_lp_irreg(&ifd, p),
            Err(crate::FdarError::InvalidParameter { parameter: "p", .. })
        ));
    }
}
