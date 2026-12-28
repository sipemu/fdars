//! Clusters, geodesics, box plots and models of aligned curves against definitions (GH #134).

#![allow(clippy::field_reassign_with_default)]

use super::clustering::kmeans_pp_weighted_draw;
use super::differentiable::{generic_linear_interp, generic_srsf_central_diff};
use super::dpmeans::searchsorted_right;
use super::outlier::tukey_fence;
use super::persistence::{build_persistence_pairs, count_peaks};
use super::srsf_smoothing::r_nknots;
use super::*;
use crate::matrix::{FdCurveSet, FdMatrix};
use crate::test_helpers::lcg_values;
use rand::{rngs::StdRng, SeedableRng};

fn grid(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1) as f64).collect()
}

fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (j, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= tol, "{j}: {x} instead of {y}");
    }
}

/// Bumps at different places, with different heights and starts
fn bumps(n: usize, m: usize) -> FdMatrix {
    let mut x = FdMatrix::zeros(n, m);
    for i in 0..n {
        let center = 0.35 + 0.3 * ((i * 3) % n) as f64 / n as f64;
        for (j, u) in grid(m).iter().enumerate() {
            let bump = (-((u - center) / 0.12).powi(2)).exp();
            x[(i, j)] = (1.0 + 0.2 * ((i * 5) % n) as f64) * bump + u + 0.3 * i as f64;
        }
    }
    x
}

// ─── Clusters ───────────────────────────────────────────────────────────────

/// Distances between random points in the plane
fn distances(n: usize) -> FdMatrix {
    let v = lcg_values(2 * n, 9);
    let mut d = FdMatrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            d[(i, j)] = (v[2 * i] - v[2 * j]).hypot(v[2 * i + 1] - v[2 * j + 1]);
        }
    }
    d
}

/// Every merge joins the two closest clusters, with the distance computed from all pairs of their points.
#[test]
fn linkage_by_definition() {
    let n = 14;
    let points = distances(n);
    let d = &points;
    for linkage in [Linkage::Single, Linkage::Complete, Linkage::Average] {
        let between = |a: &[usize], b: &[usize]| -> f64 {
            let pairs = a.iter().flat_map(|&i| b.iter().map(move |&j| d[(i, j)]));
            match linkage {
                Linkage::Single => pairs.fold(f64::INFINITY, f64::min),
                Linkage::Complete => pairs.fold(0.0, f64::max),
                Linkage::Average => pairs.sum::<f64>() / (a.len() * b.len()) as f64,
            }
        };
        let between = &between;
        let mut clusters: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
        let tree = hierarchical_from_distances(d, linkage).unwrap();
        assert_eq!(tree.merges.len(), n - 1);
        for &(i, j, height) in &tree.merges {
            let least = (0..n)
                .flat_map(|a| (0..a).map(move |b| (a, b)))
                .filter(|&(a, b)| !clusters[a].is_empty() && !clusters[b].is_empty())
                .map(|(a, b)| between(&clusters[a], &clusters[b]))
                .fold(f64::INFINITY, f64::min);
            assert!((height - least).abs() < 1e-12, "{linkage:?}");
            assert!((height - between(&clusters[i], &clusters[j])).abs() < 1e-12);
            let moved = std::mem::take(&mut clusters[j]);
            clusters[i].extend(moved);
        }
    }
    assert!(hierarchical_from_distances(&distances(2), Linkage::Single).is_ok());
    assert!(hierarchical_from_distances(&distances(1), Linkage::Single).is_err());
}

#[test]
fn medoids_by_definition() {
    let n = 14;
    let d = distances(n);
    for k in [1, 2, 3, n] {
        let mut cfg = KMedoidsConfig::default();
        cfg.k = k;
        let r = kmedoids_from_distances(&d, &cfg).unwrap();
        assert!(r.converged);
        for c in 0..k {
            let members: Vec<usize> = (0..n).filter(|&i| r.labels[i] == c).collect();
            let cost = |i: usize| members.iter().map(|&j| d[(i, j)]).sum::<f64>();
            let least = members
                .iter()
                .map(|&i| cost(i))
                .fold(f64::INFINITY, f64::min);
            assert!((cost(r.medoid_indices[c]) - least).abs() < 1e-14, "k {k}");
            assert!((r.within_distances[c] - least).abs() < 1e-14, "k {k}");
        }
        for i in 0..n {
            let own = d[(i, r.medoid_indices[r.labels[i]])];
            assert!(r.medoid_indices.iter().all(|&j| own <= d[(i, j)]));
        }
        assert!((r.total_within_distance - r.within_distances.iter().sum::<f64>()).abs() < 1e-14);
    }
    // The same place for all points: every point can become a center.
    let mut cfg = KMedoidsConfig::default();
    cfg.k = 3;
    let mut medoids = kmedoids_from_distances(&FdMatrix::zeros(3, 3), &cfg)
        .unwrap()
        .medoid_indices;
    medoids.sort_unstable();
    medoids.dedup();
    assert!(!medoids.is_empty() && medoids.iter().all(|&i| i < 3));
}

/// The next center is drawn with probabilities proportional to the weights 1, 0, 2, 5.
#[test]
fn draws_have_the_probabilities_of_the_weights() {
    let mut rng = StdRng::seed_from_u64(1);
    let mut counts = [0.0; 4];
    for _ in 0..20_000 {
        counts[kmeans_pp_weighted_draw(&[1.0, 0.0, 2.0, 5.0], 8.0, &mut rng)] += 1.0 / 20_000.0;
    }
    // Four standard deviations are at most 0.014.
    close(&counts, &[0.125, 0.0, 0.25, 0.625], 0.014);
    // As `numpy.searchsorted(cumsum(w), x, side = "right")`
    let w = [1.0, 0.0, 2.0, 5.0];
    for (x, i) in [
        (0.0, 0),
        (0.9, 0),
        (1.0, 2),
        (2.9, 2),
        (3.0, 3),
        (7.9, 3),
        (8.0, 3),
    ] {
        assert_eq!(searchsorted_right(&w, x), i, "{x}");
    }
}

/// One cluster: the template starts at the mean of the first values.
#[test]
fn one_cluster_of_the_dp_means() {
    let (t, x) = (grid(31), bumps(4, 31));
    let mut cfg = DpMeansConfig::default();
    cfg.penalty = Some(1e3);
    let r = elastic_dpmeans(&x, &t, &cfg).unwrap();
    assert_eq!((r.k, &r.labels[..]), (1, &[0; 4][..]));
    let start = x.column(0).iter().sum::<f64>() / 4.0;
    assert!((r.templates[(0, 0)] - start).abs() < 1e-12);
    for bad in [-1e-3, f64::NAN] {
        cfg.tol = bad;
        assert!(elastic_dpmeans(&x, &t, &cfg).is_err());
    }
    cfg.tol = 0.0;
    assert!(elastic_dpmeans(&x, &t, &cfg).is_ok());
}

// ─── Geodesics ──────────────────────────────────────────────────────────────

/// In the plane with a constant second coordinate the path is that of the first one alone. On `10 + 5 t` it has the
/// warps `10 + 5 gamma` and the same curves.
#[test]
fn geodesic_paths_agree() {
    let (t, x) = (grid(31), bumps(4, 31));
    let map = |v: &[f64]| -> Vec<f64> { v.iter().map(|s| 10.0 + 5.0 * s).collect() };
    let (f1, f2) = (x.row(0), x.row(1));
    let line = curve_geodesic(&f1, &f2, &t, 5, 0.0).unwrap();
    let shifted = curve_geodesic(&f1, &f2, &map(&t), 5, 0.0).unwrap();
    let set = |f: &[f64], c: f64| {
        let row = |v: &[f64]| FdMatrix::from_slice(v, 1, 31).unwrap();
        FdCurveSet {
            dims: vec![row(f), row(&vec![c; 31])],
        }
    };
    let plane = curve_geodesic_nd(&set(&f1, 2.0), &set(&f2, 6.0), &map(&t), 5, 0.0).unwrap();
    assert_eq!(plane.parameter_values, [0.0, 0.25, 0.5, 0.75, 1.0]);
    let total = line.distances[4];
    assert!(total > 0.1);
    for k in 0..5 {
        let share = k as f64 / 4.0;
        for path in [&line, &shifted] {
            assert!((path.distances[k] - share * total).abs() < 1e-9);
        }
        assert!((plane.distances[k] - share * total).abs() < 1e-9);
        close(&shifted.warps.row(k), &map(&line.warps.row(k)), 1e-7);
        close(&plane.warps.row(k), &map(&line.warps.row(k)), 1e-7);
        close(&shifted.curves.row(k), &line.curves.row(k), 1e-9);
        close(&plane.curves[0].row(k), &line.curves.row(k), 1e-9);
        close(&plane.curves[1].row(k), &[2.0 + 4.0 * share; 31], 1e-12);
    }
    close(&line.warps.row(0), &t, 1e-7);
    close(&line.curves.row(0), &f1, 0.03);
    let gamma = elastic_align_pair(&f1, &f2, &t, 0.0).gamma;
    close(&line.warps.row(4), &gamma, 0.03);
    assert!(gamma.iter().zip(&t).any(|(g, t)| (g - t).abs() > 0.1));
    assert!(curve_geodesic(&f1, &f2, &t, 2, 0.0).is_ok());
    assert!(curve_geodesic(&f1, &f2, &t, 1, 0.0).is_err());
    assert!(curve_geodesic(&[1.0], &[1.0], &[0.0], 2, 0.0).is_err());
}

// ─── Peaks ──────────────────────────────────────────────────────────────────

#[test]
fn peaks_and_their_intervals_by_hand() {
    assert_eq!(count_peaks(&[0.0, 5.0, 1.0, 3.0, 2.0, 2.0, 10.0], 0.05), 2);
    assert_eq!(count_peaks(&[0.0, 5.0, 1.0, 1.2, 1.0, 2.0, 10.0], 0.05), 1);
    assert_eq!(count_peaks(&[-7.0, -5.0, -7.0], 0.05), 1);
    for flat in [
        &[1.0, 1.0, 1.0][..],
        &[1.0, 2.0, 2.0],
        &[3.0, 1.0, 2.0],
        &[1.0, 2.0],
        &[],
    ] {
        assert_eq!(count_peaks(flat, 0.05), 0);
    }
    assert_eq!(
        build_persistence_pairs(&[2, 2, 3, 1, 1, 1]),
        [(0, 1), (2, 2), (3, 5)]
    );
    assert_eq!(build_persistence_pairs(&[4]), [(0, 0)]);
    assert!(build_persistence_pairs(&[]).is_empty());
}

// ─── Derivatives and knots ──────────────────────────────────────────────────

#[test]
fn values_and_slopes_of_the_differentiable_distance() {
    let t = [1.0, 2.0, 4.0];
    for (x, value) in [
        (0.0, 3.0),
        (1.0, 3.0),
        (1.5, 4.0),
        (2.0, 5.0),
        (3.5, -4.0),
        (4.0, -7.0),
        (9.0, -7.0),
    ] {
        assert!(
            (generic_linear_interp(&t, &[3.0, 5.0, -7.0], x) - value).abs() < 1e-14,
            "{x}"
        );
    }
    // Slopes 4, (4 - 9) / 2, -9 per half unit
    let q = generic_srsf_central_diff(&[3.0, 11.0, -7.0], &[1.0, 3.0, 5.0]);
    close(&q, &[2.0, -(2.5f64.sqrt()), -3.0], 1e-14);
    let q = generic_srsf_central_diff(&[0.0, 4.0, -5.0], &[1.0, 1.5, 2.0]);
    close(
        &q,
        &[8.0f64.sqrt(), -(5.0f64.sqrt()), -(18.0f64.sqrt())],
        1e-14,
    );
}

/// `stats:::.nknots.smspl` in R 4.5
#[test]
fn numbers_of_knots_of_smooth_spline() {
    let r = [
        (49, 49),
        (120, 69),
        (199, 99),
        (500, 118),
        (799, 139),
        (2000, 167),
        (3199, 199),
        (3200, 200),
        (5000, 204),
    ];
    for (m, knots) in r {
        assert_eq!(r_nknots(m), knots, "{m}");
    }
}

// ─── Box plots and bands ────────────────────────────────────────────────────

/// Warps on 0, 0.5, 1 with the middle values 0.5, 0.52, 0.48, 0.54 and 0.9. The central ones are 0.5, 0.52 and 0.54.
#[test]
fn phase_boxplot_by_hand() {
    let mid = [0.5, 0.52, 0.48, 0.54, 0.9];
    let values = [vec![0.0; 5], mid.to_vec(), vec![1.0; 5]].concat();
    let gammas = FdMatrix::from_column_major(values, 5, 3).unwrap();
    let b = phase_boxplot(&gammas, &grid(3), 2.0).unwrap();
    assert_eq!((b.median_index, &b.outlier_indices[..]), (1, &[4][..]));
    let at_mid = [
        b.central_lower[1],
        b.central_upper[1],
        b.fence_lower[1],
        b.fence_upper[1],
        b.whisker_lower[1],
        b.whisker_upper[1],
    ];
    close(&at_mid, &[0.5, 0.54, 0.42, 0.62, 0.48, 0.54], 1e-14);
}

#[test]
fn confidence_bands_are_quantiles_of_the_bootstrap_means() {
    let mut cfg = ShapeCiConfig::default();
    (cfg.n_bootstrap, cfg.confidence_level, cfg.max_iter) = (11, 0.8, 2);
    let (t, x) = (grid(21), bumps(3, 21));
    let ci = shape_confidence_interval(&x, &t, &cfg).unwrap();
    for j in 0..21 {
        // Positions 10 0.1 and 10 0.9 of the sorted values
        let mut v = ci.bootstrap_means.column(j).to_vec();
        v.sort_by(f64::total_cmp);
        assert!((ci.lower_band[j] - v[1]).abs() < 1e-12 && (ci.upper_band[j] - v[9]).abs() < 1e-12);
    }
    for level in [0.0, 1.0] {
        cfg.confidence_level = level;
        assert!(shape_confidence_interval(&x, &t, &cfg).is_err());
    }
}

#[test]
fn robust_means_check_their_input() {
    let (t, x) = (grid(21), bumps(2, 21));
    let mut cfg = RobustKarcherConfig::default();
    cfg.max_iter = 2;
    let both = |x: &FdMatrix, t: &[f64], cfg: &RobustKarcherConfig| {
        [
            karcher_median(x, t, cfg).is_ok(),
            robust_karcher_mean(x, t, cfg).is_ok(),
        ]
    };
    assert_eq!(both(&x, &t, &cfg), [true; 2]);
    assert_eq!(both(&bumps(1, 21), &t, &cfg), [false; 2]);
    assert_eq!(both(&x, &t[..20], &cfg), [false; 2]);
    for trim in [-0.1, 1.0, f64::NAN] {
        cfg.trim_fraction = trim;
        assert!(robust_karcher_mean(&x, &t, &cfg).is_err(), "{trim}");
    }
}

// ─── Generative models ──────────────────────────────────────────────────────

fn correlation(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let sum =
        |f: &dyn Fn(f64, f64) -> f64| a.iter().zip(b).map(|(x, y)| f(x - ma, y - mb)).sum::<f64>();
    sum(&|x, y| x * y) / (sum(&|x, _| x * x) * sum(&|_, y| y * y)).sqrt()
}

/// The scores of the samples have the covariance of the scores of the curves, and the warps belong to them.
#[test]
fn samples_of_the_generative_models() {
    use crate::elastic_fpca::{horiz_fpca, vert_fpca, warps_to_normalized_psi};
    let (m, t) = (21, grid(21));
    let x = bumps(8, m);
    let karcher = karcher_mean(&x, &t, 5, 1e-3, 0.0);
    let (vert, horiz) = (
        vert_fpca(&karcher, &t, 2).unwrap(),
        horiz_fpca(&karcher, &t, 2).unwrap(),
    );
    let n = 3000;
    let balance = 2.0;
    let joint = joint_gauss_model(&karcher, &t, 2, n, balance, 5).unwrap();
    let plain = gauss_model(&karcher, &t, 2, n, 5).unwrap();
    // Column k of the scores of the curves
    let score = |k: usize| {
        if k < 2 {
            vert.scores.column(k).to_vec()
        } else {
            horiz
                .scores
                .column(k - 2)
                .iter()
                .map(|s| balance * s)
                .collect()
        }
    };
    let covariance = |a: &[f64], b: &[f64]| {
        let n = a.len() as f64;
        let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - ma) * (y - mb))
            .sum::<f64>()
            / (n - 1.0)
    };
    let sd: Vec<f64> = (0..4)
        .map(|k| covariance(&score(k), &score(k)).sqrt())
        .collect();
    for a in 0..4 {
        for b in 0..4 {
            let of_curves = covariance(&score(a), &score(b)) / (sd[a] * sd[b]);
            let of_samples =
                covariance(joint.scores.column(a), joint.scores.column(b)) / (sd[a] * sd[b]);
            // Standard error at most sqrt(2 / 3000) = 0.026
            assert!(
                (of_samples - of_curves).abs() < 0.11,
                "{a} {b}: {of_samples} {of_curves}"
            );
            let independent = covariance(plain.scores.column(a), plain.scores.column(b));
            let scale = if a < 2 { 1.0 } else { balance } * if b < 2 { 1.0 } else { balance };
            let of_samples = independent * scale / (sd[a] * sd[b]);
            assert!(
                (of_samples - f64::from(u8::from(a == b))).abs() < 0.11,
                "{a} {b}: {of_samples}"
            );
        }
    }
    // The part of a warp along a direction grows with its score.
    for model in [&joint, &plain] {
        let psis = warps_to_normalized_psi(&model.warps, &t);
        for k in 0..2 {
            let along: Vec<f64> = psis[..200]
                .iter()
                .map(|p| {
                    (0..m)
                        .map(|j| p[j] * horiz.eigenfunctions_psi[(k, j)])
                        .sum()
                })
                .collect();
            let r = correlation(&along, &model.scores.column(2 + k)[..200]);
            assert!(r > 0.8, "{k}: {r}");
        }
        // The aligned curve is the sample at the warp. Its square root slope belongs to the first scores.
        let mut q = FdMatrix::zeros(200, m);
        for i in 0..200 {
            let aligned = reparameterize_curve(&model.samples.row(i), &t, &model.warps.row(i));
            for (j, v) in super::srsf::srsf_single(&aligned, &t)
                .into_iter()
                .enumerate()
            {
                q[(i, j)] = v;
            }
        }
        for k in 0..2 {
            let along: Vec<f64> = (0..200)
                .map(|i| {
                    (0..m)
                        .map(|j| q[(i, j)] * vert.eigenfunctions_q[(k, j)])
                        .sum()
                })
                .collect();
            let r = correlation(&along, &model.scores.column(k)[..200]);
            assert!(r > 0.8, "{k}: {r}");
        }
    }
}

#[test]
fn generative_models_on_another_time_axis() {
    let t = grid(21);
    let map = |v: &[f64]| -> Vec<f64> { v.iter().map(|s| 10.0 + 5.0 * s).collect() };
    let x = bumps(5, 21);
    let run = |t: &[f64], joint: bool| {
        let karcher = karcher_mean(&x, t, 3, 1e-3, 0.0);
        let model = if joint {
            // Without a phase part the balance has no effect on the warps.
            joint_gauss_model(&karcher, t, 1, 4, 1.0, 3)
        } else {
            gauss_model(&karcher, t, 1, 4, 3)
        };
        model.unwrap().warps
    };
    let (a, b) = (run(&t, false), run(&map(&t), false));
    for i in 0..4 {
        close(&b.row(i), &map(&a.row(i)), 1e-6);
    }
    // The joint model scales the amplitude with the axis, so only the range is compared: the inner values of the
    // warps are spread over the axis.
    let b = run(&map(&t), true);
    for i in 0..4 {
        let row = b.row(i);
        assert!(row[10] > 11.0 && row[10] < 14.0 && row.windows(2).all(|w| w[1] >= w[0]));
    }
}

/// With a very large penalty the curves are not warped at all.
#[test]
fn penalty_of_the_box_plots() {
    let (x, t) = (bumps(5, 21), grid(21));
    let r50 = |lambda: f64| {
        let plots = elastic_boxplots(&x, &t, lambda, &ElasticBoxplotConfig::default());
        plots.unwrap().phase.r50
    };
    let (free, stiff) = (r50(0.0), r50(1e6));
    assert!(free > 0.02 && stiff < 1e-6, "{free} {stiff}");
}

/// The common interface gives the fields of the results, and `aligned_mean` the means of the columns.
#[test]
fn common_interface_of_the_means() {
    let (t, x) = (grid(21), bumps(3, 21));
    let mut karcher = karcher_mean(&x, &t, 2, 1e-3, 0.0);
    let mut median = karcher_median(&x, &t, &RobustKarcherConfig::default()).unwrap();
    for (converged, n_iter) in [(true, 7), (false, 9)] {
        (karcher.converged, karcher.n_iter) = (converged, n_iter);
        (median.converged, median.n_iter) = (converged, n_iter);
        for res in [&karcher as &dyn AlignmentOutput, &median] {
            assert_eq!((res.converged(), res.n_iter()), (converged, n_iter));
        }
    }
    let mean = karcher.aligned_mean();
    assert_eq!(mean.len(), 21);
    for (j, value) in mean.iter().enumerate() {
        let sum: f64 = karcher.aligned_data.column(j).iter().sum();
        assert!((value - sum / 3.0).abs() < 1e-12);
    }
}

/// Without a bandwidth the band uses 5 % of the length of the domain, wherever it starts.
#[test]
fn local_differences_on_a_shifted_time_axis() {
    let (t, x) = (grid(31), bumps(8, 31));
    let s: Vec<f64> = t.iter().map(|t| 10.0 + 5.0 * t).collect();
    let mut cfg = LocalDifferenceConfig::default();
    cfg.method = LocalTestMethod::Scb;
    cfg.max_iter = 3;
    let run = |t: &[f64]| {
        let res = elastic_local_difference_test(&x, t, &[0, 1, 0, 1, 0, 1, 0, 1], &cfg);
        res.unwrap().amplitude
    };
    let (a, b) = (run(&t), run(&s));
    close(&b.effect, &a.effect, 1e-6);
    close(&b.lower.unwrap(), &a.lower.unwrap(), 1e-6);
    close(&b.upper.unwrap(), &a.upper.unwrap(), 1e-6);
}

#[test]
fn landmarks_without_a_value_and_fences_of_few_values() {
    for bad in [f64::NAN, f64::INFINITY] {
        assert!(landmark_shift_deltas(&[0.1, bad], LandmarkLocation::Fixed(0.2)).is_err());
        let all = [vec![0.1, 0.2], vec![0.1, bad]];
        assert!(landmark_shift_deltas_multi(&all, Some(&[0.1, 0.2])).is_err());
        assert!(landmark_shift_deltas_multi(&all[..1], Some(&[0.1, bad])).is_err());
    }
    // With less than 4 values none is outside, also if they are negative.
    for values in [&[1.0, 9.0, 2.0][..], &[-7.0, -2.0, -8.0]] {
        assert!(values.iter().all(|v| *v < tukey_fence(values, 0.1)));
    }
}
