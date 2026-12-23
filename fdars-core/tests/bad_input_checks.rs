//! Bad input must not look like an answer (GH #118, part 1): depth, metric, clustering,
//! outliers and utility functions return NaN of the usual shape, or `true` flags, and their
//! `try_*` counterparts an error.

use fdars_core::clustering::*;
use fdars_core::depth::*;
use fdars_core::dim::Dim;
use fdars_core::matrix::FdMatrix;
use fdars_core::metric::*;
use fdars_core::outliers::*;
use fdars_core::utility::*;
use fdars_core::{FdarError, ProjectionBasisType};

const D1: Dim = Dim::One;
const N: usize = 9;
const M: usize = 20;

fn grid(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1) as f64).collect()
}

fn curves(n: usize, m: usize) -> FdMatrix {
    let mut x = FdMatrix::zeros(n, m);
    for (j, t) in grid(m).into_iter().enumerate() {
        for i in 0..n {
            let u = i as f64;
            x[(i, j)] = (1.7 * u).sin() * (6.0 * t).sin() + (2.9 * u).cos() * t + 0.1 * u;
        }
    }
    x
}

/// `x` with a NaN in row `i`.
fn with_nan(x: &FdMatrix, i: usize) -> FdMatrix {
    let mut out = x.clone();
    out[(i, 3)] = f64::NAN;
    out
}

fn all_nan(v: &[f64], len: usize, what: &str) {
    assert_eq!(v.len(), len, "{what}: length");
    assert!(v.iter().all(|x| x.is_nan()), "{what}: {v:?}");
}

/// NaN exactly in row `i`.
fn only_nan(v: &[f64], i: usize, what: &str) {
    for (k, x) in v.iter().enumerate() {
        assert_eq!(x.is_nan(), k == i, "{what}: entry {k} of {v:?}");
    }
}

fn all_nan_matrix(d: &FdMatrix, shape: (usize, usize), what: &str) {
    assert_eq!(d.shape(), shape, "{what}: shape");
    all_nan(d.as_slice(), shape.0 * shape.1, what);
}

fn is_dimension<T: std::fmt::Debug>(r: Result<T, FdarError>, what: &str) {
    assert!(
        matches!(r, Err(FdarError::InvalidDimension { .. })),
        "{what}: {r:?}"
    );
}

fn is_parameter<T: std::fmt::Debug>(r: Result<T, FdarError>, what: &str) {
    assert!(
        matches!(r, Err(FdarError::InvalidParameter { .. })),
        "{what}: {r:?}"
    );
}

type Depth = fn(&FdMatrix, &FdMatrix) -> Vec<f64>;
type TryDepth = fn(&FdMatrix, &FdMatrix) -> Result<Vec<f64>, FdarError>;

/// Every infallible depth with its `try_*` counterpart.
fn depths() -> Vec<(&'static str, Depth, TryDepth)> {
    vec![
        ("band", |a, b| band(a, b, D1), |a, b| try_band(a, b, D1)),
        (
            "modified_band",
            |a, b| modified_band(a, b, D1),
            |a, b| try_modified_band(a, b, D1),
        ),
        (
            "modified_epigraph_index",
            |a, b| modified_epigraph_index(a, b, D1),
            |a, b| try_modified_epigraph_index(a, b, D1),
        ),
        (
            "fraiman_muniz",
            |a, b| fraiman_muniz(a, b, true, D1),
            |a, b| try_fraiman_muniz(a, b, true, D1),
        ),
        (
            "modal",
            |a, b| modal(a, b, 0.5, D1),
            |a, b| try_modal(a, b, 0.5, D1),
        ),
        (
            "random_projection",
            |a, b| random_projection_1d_seeded(a, b, 20, Some(1)),
            |a, b| try_random_projection_1d_seeded(a, b, 20, Some(1)),
        ),
        (
            "random_tukey",
            |a, b| random_tukey_1d_seeded(a, b, 20, Some(1)),
            |a, b| try_random_tukey_1d_seeded(a, b, 20, Some(1)),
        ),
        (
            "rpd_depth",
            |a, b| rpd_depth_1d_seeded(a, b, &grid(a.ncols()), 20, 1, Some(1)),
            |a, b| try_rpd_depth_1d_seeded(a, b, &grid(a.ncols()), 20, 1, Some(1)),
        ),
        (
            "functional_spatial",
            |a, b| functional_spatial(a, b, None, D1),
            |a, b| try_functional_spatial(a, b, None, D1),
        ),
        (
            "kernel_functional_spatial",
            |a, b| kernel_functional_spatial(a, b, None, 0.5, D1),
            |a, b| try_kernel_functional_spatial(a, b, None, 0.5, D1),
        ),
    ]
}

#[test]
fn depth_bad_input_is_nan_or_error() {
    let x = curves(N, M);
    let obj = curves(5, M);
    for (name, f, try_f) in depths() {
        let valid = f(&obj, &x);
        assert!(valid.iter().all(|v| v.is_finite()), "{name}: valid input");
        assert_eq!(
            valid,
            try_f(&obj, &x).unwrap(),
            "{name}: try_* on valid input"
        );

        for m in [M - 4, M + 4] {
            all_nan(&f(&curves(5, m), &x), 5, name);
            is_dimension(try_f(&curves(5, m), &x), name);
        }

        // A bad reference curve invalidates every depth, a bad object only its own.
        all_nan(&f(&obj, &with_nan(&x, 2)), 5, name);
        is_parameter(try_f(&obj, &with_nan(&x, 2)), name);
        let partly = f(&with_nan(&obj, 1), &x);
        only_nan(&partly, 1, name);
        assert_eq!(partly[0], valid[0], "{name}: other objects unchanged");
        is_parameter(try_f(&with_nan(&obj, 1), &x), name);

        // No objects is valid, no reference is not.
        assert!(f(&FdMatrix::zeros(0, M), &x).is_empty());
        assert!(try_f(&FdMatrix::zeros(0, M), &x).unwrap().is_empty());
        is_dimension(try_f(&obj, &FdMatrix::zeros(0, M)), name);
    }
}

#[test]
fn depth_bad_parameters_are_nan_or_error() {
    let x = curves(N, M);
    for h in [0.0, -1.0, f64::NAN] {
        all_nan(&modal(&x, &x, h, D1), N, "modal h");
        is_parameter(try_modal(&x, &x, h, D1), "modal h");
        all_nan(&kernel_functional_spatial(&x, &x, None, h, D1), N, "kfsd h");
        is_parameter(try_kernel_functional_spatial(&x, &x, None, h, D1), "kfsd h");
        assert!(modal_depth_generic(&x.row(0), &x, h).is_nan());
        is_parameter(try_modal_depth_generic(&x.row(0), &x, h), "generic h");
    }
    let short = grid(M - 1);
    let mut decreasing = grid(M);
    decreasing.reverse();
    all_nan(&functional_spatial(&x, &x, Some(&short), D1), N, "fsd grid");
    is_dimension(try_functional_spatial(&x, &x, Some(&short), D1), "fsd grid");
    all_nan(
        &functional_spatial(&x, &x, Some(&decreasing), D1),
        N,
        "fsd grid",
    );
    is_parameter(
        try_functional_spatial(&x, &x, Some(&decreasing), D1),
        "fsd grid",
    );
    all_nan(
        &kernel_functional_spatial(&x, &x, Some(&short), 0.5, D1),
        N,
        "kfsd grid",
    );
    is_dimension(
        try_kernel_functional_spatial(&x, &x, Some(&short), 0.5, D1),
        "kfsd grid",
    );
    all_nan(&rpd_depth(&x, &x, &short, 5, 1, D1), N, "rpd grid");
    is_dimension(try_rpd_depth(&x, &x, &short, 5, 1, D1), "rpd grid");
    is_parameter(try_rpd_depth(&x, &x, &grid(M), 5, M, D1), "rpd nderiv");
    is_parameter(try_random_projection(&x, &x, 0, D1), "nproj");
    is_parameter(try_random_tukey(&x, &x, 0, D1), "nproj");
    is_parameter(try_rpd_depth(&x, &x, &grid(M), 0, 1, D1), "nproj");

    assert!(modal_depth_generic(&x.row(0)[..M - 2], &x, 0.5).is_nan());
    is_dimension(
        try_modal_depth_generic(&x.row(0)[..M - 2], &x, 0.5),
        "generic length",
    );
    is_dimension(
        try_modal_depth_generic(&x.row(0), &FdMatrix::zeros(0, M), 0.5),
        "generic empty reference",
    );
}

#[test]
fn fallible_depths_reject_nan_and_shorter_curves() {
    let x = curves(N, M);
    let bad = with_nan(&x, 2);
    let short = curves(N, M - 4);
    type F = fn(&FdMatrix, &FdMatrix) -> Result<Vec<f64>, FdarError>;
    let all: [(&str, F); 8] = [
        ("half_region", |a, b| half_region_depth(a, b, D1)),
        ("mhr", |a, b| modified_half_region_depth(a, b, D1)),
        ("epigraph", |a, b| epigraph_index(a, b, D1)),
        ("hypograph", |a, b| hypograph_index(a, b, D1)),
        ("mhi", |a, b| modified_hypograph_index(a, b, D1)),
        ("linf", |a, b| linfinity_depth(a, b, D1)),
        ("extremal", |a, b| extremal_depth(a, b, D1)),
        ("erl", |a, b| extreme_rank_length_depth(a, b, D1)),
    ];
    for (name, f) in all {
        assert!(f(&x, &x).is_ok());
        is_parameter(f(&bad, &x), name);
        is_parameter(f(&x, &bad), name);
        is_dimension(f(&short, &x), name);
    }
    is_parameter(total_variation_depth(&bad, &x, D1), "tvd");
    is_parameter(total_variation_depth(&x, &bad, D1), "tvd");
    for method in [
        DepthMethod::FraimanMuniz { scale: true },
        DepthMethod::Band,
        DepthMethod::ModifiedBand,
        DepthMethod::RandomProjection { nproj: 5, seed: 1 },
        DepthMethod::HalfRegion,
        DepthMethod::Extremal,
    ] {
        is_parameter(functional_depth(&bad, method), "functional_depth");
        is_parameter(functional_boxplot(&bad, method, 1.5), "functional_boxplot");
    }
}

const FOURIER: ProjectionBasisType = ProjectionBasisType::Fourier;

type SelfDist = fn(&FdMatrix, &[f64]) -> FdMatrix;
type TrySelfDist = fn(&FdMatrix, &[f64]) -> Result<FdMatrix, FdarError>;
type CrossDist = fn(&FdMatrix, &FdMatrix, &[f64]) -> FdMatrix;
type TryCrossDist = fn(&FdMatrix, &FdMatrix, &[f64]) -> Result<FdMatrix, FdarError>;

/// Distances that take `argvals`.
fn grid_distances() -> Vec<(&'static str, SelfDist, TrySelfDist, CrossDist, TryCrossDist)> {
    vec![
        (
            "basis_coef",
            |x, t| basis_coef_self(x, t, 5, FOURIER, D1),
            |x, t| try_basis_coef_self(x, t, 5, FOURIER, D1),
            |a, b, t| basis_coef_cross(a, b, t, 5, FOURIER, D1),
            |a, b, t| try_basis_coef_cross(a, b, t, 5, FOURIER, D1),
        ),
        (
            "deriv",
            |x, t| deriv_self(x, t, 1, &[], D1),
            |x, t| try_deriv_self(x, t, 1, &[], D1),
            |a, b, t| deriv_cross(a, b, t, 1, &[], D1),
            |a, b, t| try_deriv_cross(a, b, t, 1, &[], D1),
        ),
        (
            "hausdorff",
            |x, t| hausdorff_self(x, t, None, D1),
            |x, t| try_hausdorff_self(x, t, None, D1),
            |a, b, t| hausdorff_cross(a, b, t, None, D1),
            |a, b, t| try_hausdorff_cross(a, b, t, None, D1),
        ),
        (
            "hshift",
            |x, t| hshift_self(x, t, 5, D1),
            |x, t| try_hshift_self(x, t, 5, D1),
            |a, b, t| hshift_cross(a, b, t, 5, D1),
            |a, b, t| try_hshift_cross(a, b, t, 5, D1),
        ),
        (
            "kl",
            |x, t| kl_self(x, t, 1e-6, D1),
            |x, t| try_kl_self(x, t, 1e-6, D1),
            |a, b, t| kl_cross(a, b, t, 1e-6, D1),
            |a, b, t| try_kl_cross(a, b, t, 1e-6, D1),
        ),
    ]
}

/// Distances without a grid; the argument is ignored.
fn free_distances() -> Vec<(&'static str, SelfDist, TrySelfDist, CrossDist, TryCrossDist)> {
    vec![
        (
            "dtw",
            |x, _| dtw_self(x, 2.0, 5, D1),
            |x, _| try_dtw_self(x, 2.0, 5, D1),
            |a, b, _| dtw_cross(a, b, 2.0, 5, D1),
            |a, b, _| try_dtw_cross(a, b, 2.0, 5, D1),
        ),
        (
            "fourier",
            |x, _| fourier_self(x, 4, D1),
            |x, _| try_fourier_self(x, 4, D1),
            |a, b, _| fourier_cross(a, b, 4, D1),
            |a, b, _| try_fourier_cross(a, b, 4, D1),
        ),
        (
            "soft_dtw",
            |x, _| soft_dtw_self(x, 0.5, D1),
            |x, _| try_soft_dtw_self(x, 0.5, D1),
            |a, b, _| soft_dtw_cross(a, b, 0.5, D1),
            |a, b, _| try_soft_dtw_cross(a, b, 0.5, D1),
        ),
        (
            "soft_dtw_div",
            |x, _| soft_dtw_div_self(x, 0.5, D1),
            |x, _| try_soft_dtw_div_self(x, 0.5, D1),
            |a, b, _| soft_dtw_div_cross(a, b, 0.5, D1),
            |a, b, _| try_soft_dtw_div_cross(a, b, 0.5, D1),
        ),
    ]
}

#[test]
fn distances_with_wrong_grid_are_nan() {
    let x = curves(N, M);
    let y = curves(4, M);
    let mut nan_grid = grid(M);
    nan_grid[4] = f64::NAN;
    for (name, f, try_f, g, try_g) in grid_distances() {
        for t in [grid(M - 3), grid(M + 3), Vec::new()] {
            all_nan_matrix(&f(&x, &t), (N, N), name);
            is_dimension(try_f(&x, &t), name);
            all_nan_matrix(&g(&y, &x, &t), (4, N), name);
            is_dimension(try_g(&y, &x, &t), name);
        }
        all_nan_matrix(&f(&x, &nan_grid), (N, N), name);
        is_parameter(try_f(&x, &nan_grid), name);
    }
}

#[test]
fn distances_mark_nan_curves() {
    let t = grid(M);
    let x = curves(N, M);
    let y = curves(4, M);
    let all = grid_distances().into_iter().chain(free_distances());
    for (name, f, try_f, g, try_g) in all {
        let ok = f(&x, &t);
        assert!(ok.as_slice().iter().all(|v| v.is_finite()), "{name}: valid");
        assert_eq!(ok, try_f(&x, &t).unwrap(), "{name}: try_* on valid input");
        assert_eq!(g(&y, &x, &t), try_g(&y, &x, &t).unwrap(), "{name}: try_*");

        let d = f(&with_nan(&x, 2), &t);
        let c = g(&y, &with_nan(&x, 2), &t);
        let r = g(&with_nan(&y, 1), &x, &t);
        for j in 0..N {
            for i in 0..N {
                assert_eq!(d[(i, j)].is_nan(), i == 2 || j == 2, "{name}: ({i}, {j})");
            }
            for i in 0..4 {
                assert_eq!(c[(i, j)].is_nan(), j == 2, "{name}: cross ({i}, {j})");
                assert_eq!(r[(i, j)].is_nan(), i == 1, "{name}: cross ({i}, {j})");
            }
        }
        is_parameter(try_f(&with_nan(&x, 2), &t), name);
        is_parameter(try_g(&y, &with_nan(&x, 2), &t), name);

        // No curves is valid.
        assert_eq!(f(&FdMatrix::zeros(0, M), &t).shape(), (0, 0), "{name}");
        assert_eq!(try_f(&FdMatrix::zeros(0, M), &t).unwrap().shape(), (0, 0));
    }
}

#[test]
fn cross_distances_of_different_grids_are_nan() {
    let t = grid(M);
    let x = curves(N, M);
    let short = curves(4, M - 3);
    // DTW and soft-DTW compare curves of different length by design.
    let all = grid_distances().into_iter().chain(free_distances());
    for (name, _, _, g, try_g) in all.filter(|d| !d.0.contains("dtw")) {
        all_nan_matrix(&g(&short, &x, &t), (4, N), name);
        is_dimension(try_g(&short, &x, &t), name);
    }
    assert!(dtw_cross(&short, &x, 2.0, M, D1)
        .as_slice()
        .iter()
        .all(|v| v.is_finite()));
    assert!(try_dtw_cross(&short, &x, 2.0, M, D1).is_ok());
}

#[test]
fn distance_parameters_are_checked() {
    let t = grid(M);
    let x = curves(N, M);
    for g in [0.0, -1.0, f64::NAN] {
        all_nan_matrix(&soft_dtw_self(&x, g, D1), (N, N), "gamma");
        is_parameter(try_soft_dtw_self(&x, g, D1), "gamma");
        all_nan_matrix(&dtw_self(&x, g, 5, D1), (N, N), "p");
        is_parameter(try_dtw_self(&x, g, 5, D1), "p");
    }
    // No derivative of order >= m exists; the result used to be the plain L2 distance.
    all_nan_matrix(&deriv_self(&x, &t, M, &[], D1), (N, N), "nderiv");
    is_parameter(try_deriv_self(&x, &t, M, &[], D1), "nderiv");
    // User weights of the wrong length used to be ignored.
    let w = vec![1.0; M - 5];
    let dom = || LpDomain::OneD { argvals: &t };
    all_nan_matrix(&lp_self(&x, dom(), 2.0, &w), (N, N), "lp weights");
    is_dimension(try_lp_self(&x, dom(), 2.0, &w), "lp weights");
    all_nan_matrix(&lp_cross(&x, &x, dom(), 2.0, &w), (N, N), "lp weights");
    is_dimension(try_lp_cross(&x, &x, dom(), 2.0, &w), "lp weights");
    all_nan_matrix(&deriv_self(&x, &t, 1, &w, D1), (N, N), "deriv weights");
    is_dimension(try_deriv_self(&x, &t, 1, &w, D1), "deriv weights");
}

#[test]
fn lp_grid_mismatch_is_nan() {
    let x = curves(N, M);
    let t = grid(M - 3);
    let dom = || LpDomain::OneD { argvals: &t };
    all_nan_matrix(&lp_self(&x, dom(), 2.0, &[]), (N, N), "lp_self");
    all_nan_matrix(
        &lp_cross(&curves(4, M), &x, dom(), 2.0, &[]),
        (4, N),
        "lp_cross",
    );
    is_dimension(try_lp_self(&x, dom(), 2.0, &[]), "lp_self");
    let two = LpDomain::TwoD {
        argvals_s: &grid(5),
        argvals_t: &grid(5),
    };
    all_nan_matrix(&lp_self(&x, two, 2.0, &[]), (N, N), "lp_self 2d");
}

#[test]
fn clustering_rejects_bad_input() {
    let t = grid(M);
    let x = curves(N, M);
    let bad = with_nan(&x, 2);
    let km = kmeans_fd(&x, &t, 2, 50, 1e-6, 1).unwrap();
    let fc = fuzzy_cmeans_fd(&x, &t, 2, 2.0, 50, 1e-6, 1).unwrap();
    is_parameter(kmeans_fd(&bad, &t, 2, 50, 1e-6, 1), "kmeans");
    is_parameter(km.predict(&bad, &t), "kmeans predict");
    is_parameter(fuzzy_cmeans_fd(&bad, &t, 2, 2.0, 50, 1e-6, 1), "fuzzy");
    is_parameter(fc.predict(&bad, &t), "fuzzy predict");
    let mut decreasing = t.clone();
    decreasing.reverse();
    is_parameter(kmeans_fd(&x, &decreasing, 2, 50, 1e-6, 1), "kmeans grid");

    let cl: Vec<usize> = (0..N).map(|i| i % 3).collect();
    assert_eq!(
        silhouette_score(&x, &t, &cl),
        try_silhouette_score(&x, &t, &cl).unwrap()
    );
    assert_eq!(
        calinski_harabasz(&x, &t, &cl),
        try_calinski_harabasz(&x, &t, &cl).unwrap()
    );
    for (data, grid) in [(&bad, &t), (&x, &grid(M - 1)), (&x, &decreasing)] {
        all_nan(&silhouette_score(data, grid, &cl), N, "silhouette");
        assert!(try_silhouette_score(data, grid, &cl).is_err());
        assert!(calinski_harabasz(data, grid, &cl).is_nan());
        assert!(try_calinski_harabasz(data, grid, &cl).is_err());
    }
    is_dimension(try_silhouette_score(&x, &t, &cl[..5]), "labels");
    is_dimension(try_calinski_harabasz(&x, &t, &cl[..5]), "labels");
    assert!(calinski_harabasz(&x, &t, &cl[..5]).is_nan());

    // The label that means "no label" is not a cluster.
    let mut unlabelled = cl.clone();
    unlabelled[4] = usize::MAX;
    all_nan(&silhouette_score(&x, &t, &unlabelled), N, "labels");
    is_parameter(try_silhouette_score(&x, &t, &unlabelled), "labels");
    assert!(calinski_harabasz(&x, &t, &unlabelled).is_nan());
}

#[test]
fn cluster_scores_from_distances_reject_bad_input() {
    let t = grid(M);
    let x = curves(N, M);
    let cl: Vec<usize> = (0..N).map(|i| i % 3).collect();
    let d = lp_self(&x, LpDomain::OneD { argvals: &t }, 2.0, &[]);
    assert_eq!(
        silhouette_score_from_distances(&d, &cl),
        try_silhouette_score_from_distances(&d, &cl).unwrap()
    );
    assert_eq!(
        calinski_harabasz_from_distances(&d, &cl),
        try_calinski_harabasz_from_distances(&d, &cl).unwrap()
    );
    let mut bad = d.clone();
    bad[(2, 5)] = f64::NAN;
    bad[(5, 2)] = f64::NAN;
    all_nan(&silhouette_score_from_distances(&bad, &cl), N, "silhouette");
    is_parameter(try_silhouette_score_from_distances(&bad, &cl), "silhouette");
    assert!(calinski_harabasz_from_distances(&bad, &cl).is_nan());
    is_parameter(try_calinski_harabasz_from_distances(&bad, &cl), "ch");
    let rect = FdMatrix::zeros(N, N - 1);
    assert!(calinski_harabasz_from_distances(&rect, &cl).is_nan());
    is_dimension(try_silhouette_score_from_distances(&rect, &cl), "square");
}

#[test]
fn lrt_outliers_with_bad_input() {
    let x = curves(N, M);
    let bad = with_nan(&x, 2);
    let thr = outliers_threshold_lrt(&x, 20, 0.1, 0.1, 3, 0.9);
    assert_eq!(
        thr,
        try_outliers_threshold_lrt(&x, 20, 0.1, 0.1, 3, 0.9).unwrap()
    );
    assert_eq!(
        detect_outliers_lrt(&x, 1.2, 0.1),
        try_detect_outliers_lrt(&x, 1.2, 0.1).unwrap()
    );

    // Flags have no NaN: `true` keeps the curves from passing as clean.
    assert_eq!(detect_outliers_lrt(&bad, 1.2, 0.1), vec![true; N]);
    is_parameter(try_detect_outliers_lrt(&bad, 1.2, 0.1), "data");
    assert_eq!(detect_outliers_lrt(&x, f64::NAN, 0.1), vec![true; N]);
    is_parameter(try_detect_outliers_lrt(&x, f64::NAN, 0.1), "threshold");

    assert!(outliers_threshold_lrt(&bad, 20, 0.1, 0.1, 3, 0.9).is_nan());
    is_parameter(
        try_outliers_threshold_lrt(&bad, 20, 0.1, 0.1, 3, 0.9),
        "data",
    );
    let (t, dist) = outliers_threshold_lrt_with_dist(&bad, 20, 0.1, 0.1, 3, 0.9);
    assert!(t.is_nan());
    all_nan(&dist, 20, "bootstrap distribution");
    for percentile in [-0.1, 1.5, f64::NAN] {
        assert!(outliers_threshold_lrt(&x, 20, 0.1, 0.1, 3, percentile).is_nan());
        is_parameter(
            try_outliers_threshold_lrt_with_dist(&x, 20, 0.1, 0.1, 3, percentile),
            "percentile",
        );
    }
    is_dimension(try_detect_outliers_lrt(&curves(2, M), 1.2, 0.1), "n < 3");
}

#[test]
fn fallible_outlier_functions_reject_nan() {
    let bad = with_nan(&curves(N, M), 2);
    is_parameter(outliergram(&bad, 1.5), "outliergram");
    is_parameter(magnitude_shape_outlyingness(&bad), "ms");
    is_parameter(tvdmss(&bad, TvdMssConfig::default()), "tvdmss");
    is_parameter(muod(&bad, MuodConfig::default()), "muod");
    is_parameter(depthgram(&bad, DepthgramConfig::default()), "depthgram");
}

#[test]
fn utility_bad_input_is_nan_or_error() {
    let t = grid(M);
    let x = curves(N, M);
    let (a, b) = (x.row(0), x.row(1));
    assert_eq!(
        integrate_simpson(&a, &t),
        try_integrate_simpson(&a, &t).unwrap()
    );
    assert!(integrate_simpson(&a, &t[1..]).is_nan());
    is_dimension(try_integrate_simpson(&a, &t[1..]), "integrate");
    assert!(integrate_simpson(&[], &[]).is_nan());
    is_dimension(try_integrate_simpson(&[], &[]), "integrate");

    assert_eq!(
        inner_product(&a, &b, &t),
        try_inner_product(&a, &b, &t).unwrap()
    );
    assert!(inner_product(&a, &b[1..], &t).is_nan());
    assert!(inner_product(&a, &b, &t[1..]).is_nan());
    is_dimension(try_inner_product(&a, &b[1..], &t), "inner_product");

    all_nan_matrix(&inner_product_matrix(&x, &t[1..]), (N, N), "gram");
    is_dimension(try_inner_product_matrix(&x, &t[1..]), "gram");
    is_parameter(try_inner_product_matrix(&with_nan(&x, 2), &t), "gram");
    assert_eq!(
        inner_product_matrix(&x, &t),
        try_inner_product_matrix(&x, &t).unwrap()
    );
}

#[test]
fn pcvm_and_rp_statistics_check_input() {
    // Gram matrix of three points, packed lower triangle.
    let gram = [1.0, 0.2, 2.0, -0.3, 0.4, 1.5];
    let adot = compute_adot(3, &gram);
    assert_eq!(adot, try_compute_adot(3, &gram).unwrap());
    let mut bad = gram;
    bad[1] = f64::NAN;
    all_nan(&compute_adot(3, &bad), adot.len(), "adot");
    is_parameter(try_compute_adot(3, &bad), "adot");
    is_dimension(try_compute_adot(4, &gram), "adot");

    let r = [0.5, -1.0, 0.7];
    assert_eq!(
        pcvm_statistic(&adot, &r),
        try_pcvm_statistic(&adot, &r).unwrap()
    );
    // A short Adot vector used to drop terms from the sum.
    assert!(pcvm_statistic(&adot[..2], &r).is_nan());
    is_dimension(try_pcvm_statistic(&adot[..2], &r), "pcvm");

    let ord = [2, 1, 3, 3, 2, 1];
    assert_eq!(rp_stat(&ord, &r, 2), try_rp_stat(&ord, &r, 2).unwrap());
    let nan = rp_stat(&ord, &r, 3);
    all_nan(&nan.cvm, 3, "rp cvm");
    all_nan(&nan.ks, 3, "rp ks");
    is_dimension(try_rp_stat(&ord, &r, 3), "rp");
    // Indices are 1-based; others used to be skipped.
    all_nan(&rp_stat(&[2, 1, 0], &r, 1).ks, 1, "rp index");
    is_parameter(try_rp_stat(&[2, 1, 4], &r, 1), "rp index");
}

#[test]
fn knn_checks_input() {
    // Two test points, three training points.
    let d = FdMatrix::from_column_major(vec![1.0, 5.0, 2.0, 4.0, 9.0, 0.5], 2, 3).unwrap();
    let y = [10.0, 20.0, 60.0];
    assert_eq!(knn_predict(&d, &y, 2), vec![15.0, 40.0]);
    assert_eq!(try_knn_predict(&d, &y, 2).unwrap(), vec![15.0, 40.0]);
    all_nan(&knn_predict(&d, &y[..2], 2), 2, "length of y");
    is_dimension(try_knn_predict(&d, &y[..2], 2), "length of y");
    all_nan(&knn_predict(&d, &y, 0), 2, "k = 0");
    is_parameter(try_knn_predict(&d, &y, 0), "k = 0");
    all_nan(
        &knn_predict(&FdMatrix::zeros(2, 0), &[], 1),
        2,
        "no training data",
    );
    let mut bad = d.clone();
    bad[(1, 0)] = f64::NAN;
    only_nan(&knn_predict(&bad, &y, 2), 1, "NaN distance");
    is_parameter(try_knn_predict(&bad, &y, 2), "NaN distance");

    // Leave-one-out with k = 1 on points 0, 1, 3 and responses 1, 2, 4:
    // the nearest neighbours are 1, 0, 1, so the squared errors are 1, 1, 4.
    let d = FdMatrix::from_column_major(vec![0.0, 1.0, 3.0, 1.0, 0.0, 2.0, 3.0, 2.0, 0.0], 3, 3)
        .unwrap();
    let y = [1.0, 2.0, 4.0];
    assert_eq!(knn_loocv(&d, &y, 1), 2.0);
    assert_eq!(try_knn_loocv(&d, &y, 1).unwrap(), 2.0);
    let mut bad = d.clone();
    bad[(0, 1)] = f64::NAN;
    assert_eq!(knn_loocv(&bad, &y, 1), f64::INFINITY);
    is_parameter(try_knn_loocv(&bad, &y, 1), "NaN distance");
    assert_eq!(knn_loocv(&FdMatrix::zeros(1, 1), &[1.0], 1), f64::INFINITY);
    is_dimension(
        try_knn_loocv(&FdMatrix::zeros(1, 1), &[1.0], 1),
        "one point",
    );
}
