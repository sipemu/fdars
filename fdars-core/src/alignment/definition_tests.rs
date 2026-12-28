//! Scores, warps and helpers of the alignment against hand calculations and definitions (GH #134).

#![allow(clippy::field_reassign_with_default)]
#![allow(deprecated)]

use super::karcher::{downsample_uniform, relative_change, select_template};
use super::quality::triplet_indices;
use super::srsf::srsf_single;
use super::*;
use crate::error::FdarError;
use crate::matrix::{FdCurveSet, FdMatrix};

fn grid(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1) as f64).collect()
}

fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (j, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= tol, "{j}: {x} instead of {y}");
    }
}

fn rows(rows: &[&[f64]]) -> FdMatrix {
    let m = rows[0].len();
    let data = (0..m).flat_map(|j| rows.iter().map(move |r| r[j]));
    FdMatrix::from_column_major(data.collect(), rows.len(), m).unwrap()
}

/// Bumps at different places, with different heights
fn bumps(n: usize, t: &[f64]) -> FdMatrix {
    let mut x = FdMatrix::zeros(n, t.len());
    let span = t[t.len() - 1] - t[0];
    for i in 0..n {
        let center = 0.35 + 0.3 * ((i * 3) % n) as f64 / n as f64;
        for (j, s) in t.iter().enumerate() {
            let u = (s - t[0]) / span;
            x[(i, j)] = (1.0 + 0.2 * i as f64) * (-((u - center) / 0.12).powi(2)).exp() + u;
        }
    }
    x
}

// ─── Quality of an alignment ────────────────────────────────────────────────

/// Two curves on the points 10, 11, 12 with the Simpson weights 1/3, 4/3, 1/3
#[test]
fn registration_scores_by_hand() {
    let t = [10.0, 11.0, 12.0];
    // Mean (1, 0, 3), differences to it (-1, 1, 2) and (1, -1, -2)
    let x = rows(&[&[0.0, 1.0, 5.0], &[2.0, -1.0, 1.0]]);
    assert!((least_squares_score(&x, &t).unwrap() - 3.0).abs() < 1e-14);
    // Derivatives of the differences: 2.5, 1.5, 0.5, so the second term is (6.25 + 4 2.25 + 0.25) / 3
    let sobolev = sobolev_least_squares_score(&x, &t, 0.3).unwrap();
    assert!(
        (sobolev - (3.0 + 0.3 * 15.5 / 3.0)).abs() < 1e-13,
        "{sobolev}"
    );
    // Without their means: (-1, 0, 1), (-1, -1, 5), (2, -1, 2), and nothing. The correlations of the first three
    // are sqrt(3/5), 0 and 2 / sqrt(10).
    let x = rows(&[&[4.0, 5.0, 6.0], &[0.0, 0.0, 6.0], &[3.0, 0.0, 3.0]]);
    let sum = 0.6f64.sqrt() + 2.0 / 10.0f64.sqrt();
    assert!((pairwise_correlation_score(&x, &t).unwrap() - sum / 3.0).abs() < 1e-14);
    let x = rows(&[
        &[4.0, 5.0, 6.0],
        &[0.0, 0.0, 6.0],
        &[3.0, 0.0, 3.0],
        &[2.0; 3],
    ]);
    assert!((pairwise_correlation_score(&x, &t).unwrap() - sum / 6.0).abs() < 1e-14);
}

#[test]
fn registration_scores_need_curves_and_points() {
    let scores = |x: &FdMatrix, t: &[f64]| {
        [
            least_squares_score(x, t),
            sobolev_least_squares_score(x, t, 0.5),
            pairwise_correlation_score(x, t),
        ]
    };
    let two = rows(&[&[1.0, 2.0], &[2.0, 5.0]]);
    assert!(scores(&two, &[0.0, 1.0]).iter().all(Result::is_ok));
    let bad = [
        (FdMatrix::zeros(0, 3), vec![0.0, 1.0, 2.0]),
        (FdMatrix::zeros(3, 0), vec![]),
        (FdMatrix::zeros(3, 1), vec![0.0]),
        (rows(&[&[1.0, f64::NAN], &[1.0, 2.0]]), vec![0.0, 1.0]),
        (two.clone(), vec![1.0, 1.0]),
        (two, vec![0.0, 1.0, 2.0]),
    ];
    for (x, t) in &bad {
        assert!(scores(x, t).iter().all(Result::is_err), "{:?}", x.shape());
    }
    assert!(pairwise_correlation_score(&FdMatrix::zeros(1, 3), &grid(3)).is_err());
}

#[test]
fn alignment_quality_by_hand() {
    let t = [0.0, 1.0, 2.0];
    let data = rows(&[&[0.0, 1.0, 5.0], &[2.0, -1.0, 5.0]]);
    let aligned = rows(&[&[1.0, 1.0, 2.0], &[2.0, -0.5, 0.0]]);
    let gammas = rows(&[&[0.0, 0.5, 2.0], &[0.0, 1.0, 2.0]]);
    let karcher = |t: &[f64]| {
        KarcherMeanResult::new(
            vec![0.0; t.len()],
            vec![0.0; t.len()],
            gammas.clone(),
            aligned.clone(),
            1,
            true,
            None,
        )
    };
    let q = try_alignment_quality(&data, &karcher(&t), &t).unwrap();
    // Differences to the mean: 1, 1, 0 and 0.5, 0.75, 1. Weights 1/3, 4/3, 1/3
    let (total, amplitude) = (5.0 / 3.0, (0.25 + 4.0 * 0.5625 + 1.0) / 3.0);
    assert!((q.total_variance - total).abs() < 1e-14);
    assert!((q.amplitude_variance - amplitude).abs() < 1e-14);
    assert!((q.phase_variance - (total - amplitude)).abs() < 1e-14);
    assert!((q.phase_fraction() - (1.0 - amplitude / total)).abs() < 1e-14);
    // Without variance at first the ratio is 1.
    close(&q.pointwise_variance_ratio, &[0.25, 0.5625, 1.0], 1e-14);
    assert!((q.mean_variance_reduction - 1.8125 / 3.0).abs() < 1e-14);
    let complexity = warp_complexity(&[0.0, 0.5, 2.0], &t);
    assert!(complexity > 0.1);
    close(&q.warp_complexity, &[complexity, 0.0], 1e-7);
    assert!((q.mean_warp_complexity - complexity / 2.0).abs() < 1e-7);
    // gamma = (t^2 + t^2 / 0 ...) is the parabola t^2 / 2 with the second derivative 1.
    close(&q.warp_smoothness, &[2.0, 0.0], 1e-13);
    assert!((q.mean_warp_smoothness - 1.0).abs() < 1e-13);
    // On uneven points every ratio counts with the width of its cell: 1, 2 and 3.
    let t = [0.0, 1.0, 4.0];
    let q = try_alignment_quality(&data, &karcher(&t), &t);
    let mean = q.unwrap().mean_variance_reduction;
    assert!(
        (mean - (0.25 + 2.0 * 0.5625 + 3.0) / 6.0).abs() < 1e-14,
        "{mean}"
    );
}

#[test]
fn consistency_is_the_mean_over_triplets() {
    let t = grid(31);
    let x = bumps(4, &t);
    let all = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)];
    assert_eq!(triplet_indices(4, 0), all);
    assert_eq!(triplet_indices(4, 3), all[..3]);
    assert_eq!(triplet_indices(4, 9), all);
    assert_eq!(triplet_indices(3, 0), all[..1]);
    assert_eq!(triplet_indices(7, 0).len(), 35);
    let w = crate::helpers::simpsons_weights(&t);
    let gamma = |i: usize, j: usize| elastic_align_pair(&x.row(i), &x.row(j), &t, 0.01).gamma;
    let deviation = |&(i, j, k): &(usize, usize, usize)| {
        let composed = compose_warps(&gamma(i, j), &gamma(j, k), &t);
        let direct = gamma(i, k);
        let square = |l: usize| w[l] * (composed[l] - direct[l]).powi(2);
        (0..31).map(square).sum::<f64>().sqrt()
    };
    for n in [1, 3, 4] {
        let mean = all[..n].iter().map(deviation).sum::<f64>() / n as f64;
        assert!(mean > 1e-3);
        assert!((pairwise_consistency(&x, &t, 0.01, n) - mean).abs() < 1e-12);
    }
}

#[test]
fn bending_energy_needs_three_points() {
    assert_eq!(warp_smoothness(&[0.0, 1.0], &[0.0, 1.0]), 0.0);
    // t^2 / 2 on 0, 1, 2
    assert!((warp_smoothness(&[0.0, 0.5, 2.0], &[0.0, 1.0, 2.0]) - 2.0).abs() < 1e-13);
}

// ─── Warps ──────────────────────────────────────────────────────────────────

#[test]
fn inverse_warp_on_another_time_axis() {
    // gamma has the corner (12, 11), the inverse the corner (11, 12).
    let t = [10.0, 11.0, 12.0, 13.0, 14.0];
    let inverse = invert_warp(&[10.0, 10.5, 11.0, 12.5, 14.0], &t).unwrap();
    close(
        &inverse,
        &[10.0, 12.0, 12.0 + 2.0 / 3.0, 13.0 + 1.0 / 3.0, 14.0],
        1e-12,
    );
    close(
        &invert_warp(&[3.0, 5.0], &[3.0, 5.0]).unwrap(),
        &[3.0, 5.0],
        1e-14,
    );
    assert!(invert_warp(&[3.0], &[3.0]).is_err());
}

/// The time axis has no meaning for alignments without a penalty.
#[test]
fn alignments_on_a_shifted_and_stretched_time_axis() {
    let t = grid(41);
    let map = |v: &[f64]| -> Vec<f64> { v.iter().map(|s| 10.0 + 5.0 * s).collect() };
    let s = map(&t);
    let x = bumps(4, &t);
    let pair = |t: &[f64]| elastic_align_pair(&x.row(0), &x.row(1), t, 0.0);
    let (a, b) = (pair(&t), pair(&s));
    close(&b.gamma, &map(&a.gamma), 1e-10);
    close(&b.f_aligned, &a.f_aligned, 1e-10);
    assert!((a.distance - b.distance).abs() < 1e-10 && a.distance > 0.1);
    let marks = |t: &[f64], at: &dyn Fn(f64) -> f64| {
        let pairs = [(at(0.4), at(0.35)), (at(0.7), at(0.8))];
        elastic_align_pair_constrained(&x.row(0), &x.row(1), t, &pairs, 0.0)
    };
    let (a, b) = (marks(&t, &|u| u), marks(&s, &|u| 10.0 + 5.0 * u));
    close(&b.gamma, &map(&a.gamma), 1e-10);
    assert!((a.gamma[16] - 0.35).abs() < 1e-12 && (a.gamma[28] - 0.8).abs() < 1e-12);
    let mean = |t: &[f64]| karcher_mean(&x, t, 3, 1e-6, 0.0);
    let (a, b) = (mean(&t), mean(&s));
    close(&b.mean, &a.mean, 1e-8);
    for i in 0..4 {
        close(&b.gammas.row(i), &map(&a.gammas.row(i)), 1e-8);
    }
}

/// `matrix(i, j)` is the distance of the curves i and j.
#[test]
fn phase_distances_are_at_their_place() {
    let t = grid(21);
    let x = bumps(4, &t);
    let d = phase_self_distance_matrix(&x, &t, 0.0);
    for i in 0..4 {
        for j in 0..4 {
            let direct = phase_distance_pair(&x.row(i), &x.row(j), &t, 0.0);
            let (i0, j0) = (i.min(j), i.max(j));
            let upper = phase_distance_pair(&x.row(i0), &x.row(j0), &t, 0.0);
            assert_eq!(d[(i, j)], if i == j { 0.0 } else { upper });
            assert!(i == j || direct > 0.01);
        }
    }
    let none = FdMatrix::zeros(0, 21);
    assert_eq!(
        elastic_cross_distance_matrix(&none, &x, &t, 0.0).shape(),
        (0, 4)
    );
    assert_eq!(
        elastic_cross_distance_matrix(&x, &none, &t, 0.0).shape(),
        (4, 0)
    );
}

// ─── Steps of the Karcher mean ──────────────────────────────────────────────

#[test]
fn steps_of_the_karcher_mean_by_hand() {
    assert!((relative_change(&[3.0, 4.0], &[3.0, 7.0]) - 0.6).abs() < 1e-15);
    assert!((relative_change(&[3.0, 4.0], &[0.0, 0.0]) - 1.0).abs() < 1e-15);
    let v: Vec<f64> = (0..10).map(|j| (j * j) as f64).collect();
    let t: Vec<f64> = (0..10).map(f64::from).collect();
    let points = |m: usize, factor| downsample_uniform(&v[..m], &t[..m], factor);
    assert_eq!(points(9, 4), (vec![0.0, 16.0, 64.0], vec![0.0, 4.0, 8.0]));
    assert_eq!(
        points(10, 4),
        (vec![0.0, 16.0, 64.0, 81.0], vec![0.0, 4.0, 8.0, 9.0])
    );
    assert_eq!(points(5, 1), (v[..5].to_vec(), t[..5].to_vec()));
    assert_eq!(points(3, 2), (vec![0.0, 4.0], vec![0.0, 2.0]));
    assert_eq!(points(2, 4), (vec![0.0, 1.0], vec![0.0, 1.0]));
    // The mean is (2, 2): the second row is the closest one, the last one has the same distance.
    let q = rows(&[&[0.0, 0.0], &[2.0, 3.0], &[4.0, 4.0], &[2.0, 1.0]]);
    let f = rows(&[&[1.0, 0.0], &[2.0, 0.0], &[3.0, 0.0], &[4.0, 0.0]]);
    let template = select_template(&q, &f, &[0.0, 1.0]);
    assert_eq!(template, (vec![2.0, 3.0], vec![2.0, 0.0]));
}

// ─── Closed curves ──────────────────────────────────────────────────────────

#[test]
fn a_repeated_first_point_is_found() {
    use super::closed::repeats_first_point;
    assert!(repeats_first_point(&[0.0, 1.0, 0.0]) && !repeats_first_point(&[0.0, 1.0, 0.5]));
    assert!(!repeats_first_point(&[]) && !repeats_first_point(&[1.0, 1.0]));
    // Relative to the range of the values, whatever their unit
    for unit in [1e-12, 1.0, 1e12] {
        let ends = |e: f64| repeats_first_point(&[0.0, 2.0 * unit, unit, e * unit]);
        assert!(ends(1.9e-10) && ends(-1.9e-10) && !ends(2.1e-10) && !ends(-2.1e-10));
    }
    // Rounding errors of large values: 4 eps 1e8 = 8.9e-8
    let ends = |e: f64| repeats_first_point(&[1e8, 1e8 + 1.0, 1e8 - 1.0, 1e8 + e]);
    assert!(ends(6e-8) && !ends(2e-7));
}

#[test]
fn closed_alignments_check_their_input() {
    let t = grid(12);
    let f: Vec<f64> = t.iter().map(|s| (6.0 * s).sin()).collect();
    assert!(elastic_align_pair_closed(&f, &f[..11], &t, 0.0).is_err());
    assert!(elastic_align_pair_closed(&f[..11], &f[..11], &t, 0.0).is_err());
    assert!(elastic_align_pair_closed(&f, &f, &t[..11], 0.0).is_err());
    assert!(elastic_align_pair_closed(&[1.0], &[1.0], &[0.0], 0.0).is_err());
    assert!(elastic_align_pair_closed(&[1.0, 2.0], &[1.0, 2.0], &[0.0, 1.0], 0.0).is_ok());
    let g: Vec<f64> = t.iter().map(|s| (5.0 * s).cos()).collect();
    let r = elastic_align_pair_closed(&f, &g, &t, 0.0).unwrap();
    assert!(r.distance > 0.01 && r.distance != 1.0);
    assert_eq!(
        elastic_distance_closed(&f, &g, &t, 0.0).unwrap(),
        r.distance
    );
    let mut cfg = ClosedAlignConfig::default();
    assert!(cfg.validate().is_ok());
    cfg.warp_optim.lambda = -1.0;
    assert!(matches!(
        cfg.validate(),
        Err(FdarError::InvalidParameter { .. })
    ));
}

// ─── Curves with several coordinates ────────────────────────────────────────

/// Aligned curves of an R^2 mean: 4 curves with 3 points
fn aligned_nd() -> KarcherMeanResultNd {
    let x = rows(&[
        &[1.0, 4.0, 2.0],
        &[0.0, 1.0, 7.0],
        &[3.0, 3.0, 1.0],
        &[2.0, 6.0, 5.0],
    ]);
    let y = rows(&[
        &[2.0, 0.0, 1.0],
        &[5.0, 1.0, 1.5],
        &[1.0, 8.0, 2.0],
        &[0.0, 2.0, 9.0],
    ]);
    KarcherMeanResultNd {
        mean: vec![],
        mean_srsf: vec![],
        gammas: FdMatrix::zeros(4, 3),
        aligned_data: vec![x, y],
        n_iter: 1,
        converged: true,
    }
}

#[test]
fn covariance_of_curves_in_the_plane() {
    let result = aligned_nd();
    let cov = karcher_covariance_nd(&result, &grid(3)).unwrap();
    assert_eq!(cov.shape(), (6, 6));
    let value = |i: usize, p: usize| result.aligned_data[p / 3][(i, p % 3)];
    let mean = |p: usize| (0..4).map(|i| value(i, p)).sum::<f64>() / 4.0;
    for p in 0..6 {
        for q in 0..6 {
            let c: f64 = (0..4)
                .map(|i| (value(i, p) - mean(p)) * (value(i, q) - mean(q)))
                .sum();
            assert!((cov[(p, q)] - c / 3.0).abs() < 1e-13, "{p} {q}");
        }
    }
    // First point of x: 1, 0, 3, 2 has the variance 5/3.
    assert!((cov[(0, 0)] - 5.0 / 3.0).abs() < 1e-14);
    let mut large = result.clone();
    large.aligned_data = vec![FdMatrix::zeros(2, 5001); 2];
    assert!(karcher_covariance_nd(&large, &grid(5001)).is_err());
}

/// The components of all curves together give the curves back, on even and uneven points.
#[test]
fn components_of_curves_in_the_plane() {
    let result = aligned_nd();
    // Widths of the cells relative to their mean: 1, 1, 1 and 0.5, 1, 1.5
    for (t, widths) in [
        ([0.0, 0.5, 1.0], [1.0; 3]),
        ([0.0, 1.0, 4.0], [0.5, 1.0, 1.5]),
    ] {
        let pca = pca_nd(&result, &t, 9).unwrap();
        assert_eq!(pca.scores.shape(), (4, 3));
        let mut total = 0.0;
        for (d, x) in result.aligned_data.iter().enumerate() {
            for j in 0..3 {
                let mean = x.column(j).iter().sum::<f64>() / 4.0;
                for i in 0..4 {
                    let sum: f64 = (0..3)
                        .map(|k| pca.scores[(i, k)] * pca.components[d][(k, j)])
                        .sum();
                    assert!((mean + sum - x[(i, j)]).abs() < 1e-12, "{d} {i} {j}");
                    total += widths[j] * (x[(i, j)] - mean).powi(2) / 3.0;
                }
            }
        }
        let inner = |k: usize, l: usize| -> f64 {
            let c = &pca.components;
            (0..6)
                .map(|p| widths[p % 3] * c[p / 3][(k, p % 3)] * c[p / 3][(l, p % 3)])
                .sum()
        };
        let mut share = 0.0;
        for k in 0..3 {
            for l in 0..3 {
                assert!((inner(k, l) - f64::from(u8::from(k == l))).abs() < 1e-12);
            }
            let variance = pca.scores.column(k).iter().map(|s| s * s).sum::<f64>() / 3.0;
            assert!((variance - pca.explained_variance[k]).abs() < 1e-11);
            share += variance / total;
            assert!((pca.cumulative_variance[k] - share).abs() < 1e-12);
        }
        assert_eq!(pca_nd(&result, &t, 1).unwrap().scores.shape(), (4, 1));
    }
}

#[test]
fn limits_of_the_components_of_curves_in_the_plane() {
    let of = |n: usize, m: usize| {
        let mut r = aligned_nd();
        r.aligned_data = vec![FdMatrix::zeros(n, m); 2];
        r
    };
    assert!(karcher_covariance_nd(&of(1, 3), &grid(3)).is_err());
    assert!(karcher_covariance_nd(&of(2, 3), &grid(3)).is_ok());
    assert!(pca_nd(&of(1, 3), &grid(3), 1).is_err());
    assert!(pca_nd(&of(3, 1), &[0.0], 1).is_err());
    assert!(pca_nd(&of(3, 3), &grid(3), 0).is_err());
    assert!(pca_nd(&of(3, 3), &grid(4), 1).is_err());
    // Without variance the shares are 0.
    let pca = pca_nd(&of(2, 2), &grid(2), 1).unwrap();
    assert_eq!(pca.cumulative_variance, [0.0]);
}

fn curve_set(rows: &[&[f64]]) -> FdCurveSet {
    let dims = rows
        .iter()
        .map(|r| FdMatrix::from_slice(r, 1, r.len()).unwrap());
    FdCurveSet {
        dims: dims.collect(),
    }
}

#[test]
fn empty_curve_sets_are_errors() {
    let t = grid(3);
    let (one, none) = (curve_set(&[&[1.0, 2.0, 4.0]]), FdCurveSet { dims: vec![] });
    let no_curves = FdCurveSet {
        dims: vec![FdMatrix::zeros(0, 3)],
    };
    assert!(try_elastic_align_pair_nd(&one, &one, &t, 0.0).is_ok());
    for empty in [&none, &no_curves] {
        assert!(try_elastic_align_pair_nd(&one, empty, &t, 0.0).is_err());
        assert!(try_elastic_align_pair_nd(empty, &one, &t, 0.0).is_err());
        assert!(try_elastic_align_pair_nd(empty, empty, &t, 0.0).is_err());
    }
}

// ─── Options of the optimisation ────────────────────────────────────────────

/// A constant second coordinate, or landmarks that lie on the best path, do not change the warp.
#[test]
fn the_same_warp_by_other_routes() {
    let t = grid(25);
    let x = bumps(4, &t);
    let (f1, f2, flat) = (x.row(0), x.row(1), vec![2.0; 25]);
    for cost in [DpEdgeCost::PiecewiseConstant, DpEdgeCost::PiecewiseLinear] {
        for scl in [1, 2, 3] {
            let mut cfg = WarpOptimConfig::default();
            (cfg.dp_cost, cfg.dp_scl, cfg.nbhd_dim) = (cost, scl, 4);
            let one = elastic_align_pair_with_config(&f1, &f2, &t, &cfg).unwrap();
            let (a, b) = (curve_set(&[&f1, &flat]), curve_set(&[&f2, &flat]));
            let two = elastic_align_pair_nd_with_config(&a, &b, &t, &cfg).unwrap();
            close(&two.gamma, &one.gamma, 1e-12);
            let on_grid = |g: f64| ((g * 24.0).round() - g * 24.0).abs() < 1e-9;
            let nodes =
                (6..19).filter(|&j| on_grid(one.gamma[j]) && (one.gamma[j] - t[j]).abs() > 0.01);
            let marks: Vec<(f64, f64)> = nodes.map(|j| (t[j], one.gamma[j])).take(1).collect();
            assert!(!marks.is_empty(), "{cost:?} {scl}");
            let c = elastic_align_pair_constrained_with_config(&f1, &f2, &t, &marks, &cfg).unwrap();
            assert!((c.distance - one.distance).abs() < 1e-9, "{cost:?} {scl}");
            close(&c.gamma, &one.gamma, 1e-9);
        }
    }
}

/// Between landmarks the weight of the bending energy is that of the whole curve: the sum of the misfit and the energy
/// becomes larger if one segment bends more or less.
#[test]
fn bending_energy_between_landmarks_has_the_right_weight() {
    let t = grid(101);
    let x = bumps(4, &t);
    let (f1, f2) = (x.row(0), x.row(1));
    let mut cfg = WarpOptimConfig::default();
    cfg.method = WarpOptimMethod::Rbfgs;
    cfg.penalty = WarpObjectivePenalty::Roughness;
    cfg.lambda_scale = WarpLambdaScale::Native;
    cfg.lambda = 1e-5;
    let marks = [(0.3, 0.2), (0.7, 0.8)];
    let align = |t: &[f64], marks: &[(f64, f64)]| {
        elastic_align_pair_constrained_with_config(&f1, &f2, t, marks, &cfg)
            .unwrap()
            .gamma
    };
    let gamma = align(&t, &marks);
    let map = |s: f64| 10.0 + 5.0 * s;
    let shifted: Vec<f64> = t.iter().map(|&s| map(s)).collect();
    let on_shifted = align(&shifted, &marks.map(|(a, b)| (map(a), map(b))));
    close(
        &on_shifted,
        &gamma.iter().map(|&s| map(s)).collect::<Vec<_>>(),
        1e-4,
    );

    let (q1, q2) = (srsf_single(&f1, &t), srsf_single(&f2, &t));
    // Weight for SRSFs that are not divided by their norms, see `WarpLambdaScale`
    let euclid = |q: &[f64]| super::optim::refined_euclid(&[q], cfg.scl);
    let weight = cfg.lambda / cfg.scl as f64 * euclid(&q1) * euclid(&q2);
    // Midpoint rule within the segment from node a to node b
    let objective = |g: &[f64], a: usize, b: usize| -> f64 {
        let h = 0.01;
        let misfit = |j: usize| {
            let slope = ((g[j + 1] - g[j]) / h).max(0.0);
            let q = crate::helpers::linear_interp(&t, &q2, 0.5 * (g[j] + g[j + 1]));
            (0.5 * (q1[j] + q1[j + 1]) - q * slope.sqrt()).powi(2) * h
        };
        let bend = |j: usize| ((g[j + 1] - 2.0 * g[j] + g[j - 1]) / (h * h)).powi(2) * h;
        (a..b).map(misfit).sum::<f64>() + weight * (a + 1..b).map(bend).sum::<f64>()
    };
    for (a, b) in [(0, 30), (30, 70), (70, 100)] {
        let scaled = |s: f64| -> Vec<f64> {
            let line =
                |j: usize| gamma[a] + (gamma[b] - gamma[a]) * (j - a) as f64 / (b - a) as f64;
            (0..101)
                .map(|j| {
                    if j <= a || j >= b {
                        gamma[j]
                    } else {
                        line(j) + s * (gamma[j] - line(j))
                    }
                })
                .collect()
        };
        let at = |s: f64| objective(&scaled(s), a, b);
        assert!(
            at(1.0) < at(0.7) && at(1.0) < at(1.3),
            "{a}: {} {} {}",
            at(0.7),
            at(1.0),
            at(1.3)
        );
    }
}

#[test]
fn factor_between_the_conventions_by_hand() {
    use super::optim::{lambda_factor, refined_euclid};
    // Twice as fine: 3, 3.5, 4
    let (q, zero) = ([3.0, 4.0], [0.0, 0.0]);
    assert!((refined_euclid(&[&q], 1) - 5.0).abs() < 1e-15);
    assert!((refined_euclid(&[&q], 2) - 37.25f64.sqrt()).abs() < 1e-14);
    assert!((refined_euclid(&[&q, &q], 2) - 74.5f64.sqrt()).abs() < 1e-14);
    assert!((lambda_factor(&[&q], &[&q], 2, 4.0) - 2.0 * 25.0 / (4.0 * 37.25)).abs() < 1e-15);
    for (a, b) in [(q, zero), (zero, q), (zero, zero)] {
        assert_eq!(lambda_factor(&[&a], &[&b], 2, 1.0), 1.0);
    }
    let cfg = WarpOptimConfig::default();
    assert!(cfg.try_rbfgs_lambda_factor(&q, &q).is_ok());
    assert!(cfg.try_rbfgs_lambda_factor(&q[..1], &q[..1]).is_err());
}

// ─── Depth and tangent vectors ──────────────────────────────────────────────

#[test]
fn elastic_depth_by_definition() {
    let t = grid(21);
    let x = bumps(4, &t);
    let depth = elastic_depth(&x, &t, 0.0).unwrap();
    for i in 0..4 {
        let of = |d: &FdMatrix| 1.0 / (1.0 + (0..4).map(|j| d[(i, j)]).sum::<f64>() / 3.0);
        let (a, p) = (of(&depth.amplitude_distances), of(&depth.phase_distances));
        assert!((depth.amplitude_depth[i] - a).abs() < 1e-14 && a < 0.95);
        assert!((depth.phase_depth[i] - p).abs() < 1e-14 && p < 0.95);
        assert!((depth.combined_depth[i] - (a * p).sqrt()).abs() < 1e-14);
    }
    assert!(elastic_depth(&bumps(2, &t), &t, 0.0).is_ok());
    assert!(elastic_depth(&bumps(1, &t), &t, 0.0).is_err());
}

/// The curves come back from their tangent vectors, whatever their size.
#[test]
fn tangent_vectors_give_the_curves_back() {
    let t = grid(201);
    // Increasing curves, so the square root slopes are smooth
    let curve = |i: usize, s: f64| {
        i as f64 + (1.0 + 2.0 * i as f64) * (s + 0.1 * (6.0 * s + i as f64).sin())
    };
    let mut x = FdMatrix::zeros(3, 201);
    for i in 0..3 {
        for (j, s) in t.iter().enumerate() {
            x[(i, j)] = curve(i, *s);
        }
    }
    let gammas = rows(&[&t[..], &t[..], &t[..]]);
    let q = srsf_transform(&x, &t);
    let karcher = KarcherMeanResult::new(x.row(1), q.row(1), gammas, x.clone(), 1, true, None);
    let back = tsrvf_inverse(&tsrvf_from_alignment(&karcher, &t), &t);
    for i in 0..3 {
        close(&back.row(i), &x.row(i), 0.01 * (1.0 + 2.0 * i as f64));
    }
}

// ─── Diagnostics and choice of lambda ───────────────────────────────────────

/// Four curves on the points 0, 1, 2 (weights 1/3, 4/3, 1/3) with the mean 0
#[test]
fn diagnostics_by_hand() {
    let t = [0.0, 1.0, 2.0];
    let data = rows(&[
        &[3.0, 0.0, 3.0],
        &[0.0, 3.0, 0.0],
        &[0.0; 3],
        &[3.0, 0.0, 3.0],
    ]);
    let aligned = rows(&[
        &[0.0, 0.6, 0.0],
        &[0.0, 3.0, 0.0],
        &[0.0; 3],
        &[0.0, 0.6, 0.0],
    ]);
    // The third warp decreases, the last one is t^2 / 2 with the energy 2.
    let gammas = rows(&[&t, &t, &[0.0, 2.5, 2.0], &[0.0, 0.5, 2.0]]);
    let karcher =
        KarcherMeanResult::new(vec![0.0; 3], vec![0.0; 3], gammas, aligned, 1, true, None);
    let mut cfg = DiagnosticConfig::default();
    (cfg.over_alignment_threshold, cfg.max_bending_energy) = (10.0, 1e3);
    let s = diagnose_alignment(&data, &karcher, &t, &cfg).unwrap();
    // Distances before: sqrt(6), sqrt(12), 0. Residuals: 0.6 sqrt(4/3), sqrt(12), 0
    let residual = 0.6 * (4.0f64 / 3.0).sqrt();
    let ratio = residual / 6.0f64.sqrt();
    for (d, (r, q)) in s.diagnostics.iter().zip([
        (residual, ratio),
        (12.0f64.sqrt(), 1.0),
        (0.0, 0.0),
        (residual, ratio),
    ]) {
        assert!((d.residual - r).abs() < 1e-14 && (d.distance_ratio - q).abs() < 1e-14);
        assert_eq!(d.is_under_aligned, d.curve_index == 1);
        assert_eq!(d.has_non_monotone, d.curve_index == 2);
        assert_eq!(
            (d.flagged, d.issues.len()),
            if d.is_under_aligned || d.has_non_monotone {
                (true, 1)
            } else {
                (false, 0)
            }
        );
    }
    assert_eq!(
        (&s.flagged_indices[..], s.n_flagged, s.health_score),
        (&[1, 2][..], 2, 0.5)
    );

    // Limits for the warps: the last curve bends, with the energy 2.
    let flagged = |cfg: &DiagnosticConfig| {
        diagnose_alignment(&data, &karcher, &t, cfg)
            .unwrap()
            .flagged_indices
    };
    cfg.max_bending_energy = 1.9;
    assert_eq!(flagged(&cfg), [1, 2, 3]);
    cfg.max_bending_energy = 1e3;
    cfg.over_alignment_threshold = 0.9 * s.diagnostics[3].warp_complexity;
    let over: Vec<bool> = diagnose_alignment(&data, &karcher, &t, &cfg)
        .unwrap()
        .diagnostics
        .iter()
        .map(|d| d.is_over_aligned)
        .collect();
    assert_eq!((over[0], over[1], over[3]), (false, false, true));
    // A small distance before the alignment is not under-aligned.
    cfg = DiagnosticConfig::default();
    cfg.under_alignment_threshold = 4.0;
    assert_eq!(flagged(&cfg), [2]);

    let mut bad = karcher.clone();
    bad.gammas = FdMatrix::zeros(3, 3);
    assert!(diagnose_alignment(&data, &bad, &t, &cfg).is_err());
    bad.gammas = FdMatrix::zeros(4, 2);
    assert!(diagnose_alignment(&data, &bad, &t, &cfg).is_err());
    let none = FdMatrix::zeros(0, 3);
    let empty = KarcherMeanResult::new(
        vec![0.0; 3],
        vec![0.0; 3],
        none.clone(),
        none.clone(),
        1,
        true,
        None,
    );
    let s = diagnose_alignment(&none, &empty, &t, &cfg).unwrap();
    assert_eq!((s.n_flagged, s.health_score), (0, 1.0));
}

#[test]
fn cross_validated_lambda_by_definition() {
    let t = grid(21);
    let x = bumps(4, &t);
    let mut cfg = LambdaCvConfig::default();
    (cfg.lambdas, cfg.n_folds, cfg.max_iter) = (vec![0.0, 0.5], 0, 3);
    // Leave one out: the distance of every curve to the mean of the others
    let score = |lambda: f64| {
        let distance = |i: usize| {
            let others: Vec<Vec<f64>> = (0..4).filter(|&k| k != i).map(|k| x.row(k)).collect();
            let others: Vec<&[f64]> = others.iter().map(Vec::as_slice).collect();
            let mean = karcher_mean(&rows(&others), &t, 3, cfg.tol, lambda).mean;
            elastic_distance(&x.row(i), &mean, &t, lambda)
        };
        (0..4).map(distance).sum::<f64>() / 4.0
    };
    let expected = [score(0.0), score(0.5)];
    let r = lambda_cv(&x, &t, &cfg).unwrap();
    close(&r.cv_scores, &expected, 1e-10);
    assert_eq!(
        r.best_lambda,
        if expected[0] <= expected[1] { 0.0 } else { 0.5 }
    );
    // Two folds of two curves: the mean of the distances within a fold, and then over the folds
    cfg.n_folds = 2;
    let folds = crate::cv::create_folds(4, 2, cfg.seed);
    let r = lambda_cv(&x, &t, &cfg).unwrap();
    let mut sum = 0.0;
    for i in 0..4 {
        let others: Vec<Vec<f64>> = (0..4)
            .filter(|&k| folds[k] != folds[i])
            .map(|k| x.row(k))
            .collect();
        let others: Vec<&[f64]> = others.iter().map(Vec::as_slice).collect();
        let mean = karcher_mean(&rows(&others), &t, 3, cfg.tol, 0.0).mean;
        sum += elastic_distance(&x.row(i), &mean, &t, 0.0);
    }
    assert!((r.cv_scores[0] - sum / 4.0).abs() < 1e-10);
    assert!(lambda_cv(&bumps(3, &t), &t, &cfg).is_err());
}

#[test]
fn single_curves_and_two_points_are_enough() {
    let (t, x) = (grid(21), bumps(3, &grid(21)));
    let one = bumps(1, &t);
    assert!(shape_mean(&one, &t, ShapeQuotient::Reparameterization, 0.0, 3, 1e-3).is_ok());
    let none = FdMatrix::zeros(0, 21);
    assert!(shape_mean(&none, &t, ShapeQuotient::Reparameterization, 0.0, 3, 1e-3).is_err());
    assert!(transfer_alignment(&one, &one, &t, &TransferAlignConfig::default()).is_ok());
    assert!(transfer_alignment(&none, &x, &t, &TransferAlignConfig::default()).is_err());
    assert!(transfer_alignment(&x, &none, &t, &TransferAlignConfig::default()).is_err());
}
