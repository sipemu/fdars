//! Norms, distances and densities on grids where Simpson's rule has negative weights (GH #142):
//! neighbouring steps that differ by a factor of 2 or more.

use fdars_core::alignment::elastic_distance;
use fdars_core::classification::fclassif_kernel;
use fdars_core::clustering::{calinski_harabasz, fuzzy_cmeans_fd, kmeans_fd, silhouette_score};
use fdars_core::density_fda::{
    inverse_lqd, lqd_transform, normalize_density, wasserstein_barycenter,
};
use fdars_core::depth::{functional_spatial, kernel_functional_spatial};
use fdars_core::dim::Dim;
use fdars_core::distance::l2_distance_matrix;
use fdars_core::fdata::{geometric_median, norm_lp, normalize_with_argvals, NormalizationMethod};
use fdars_core::fpca_variants::{dynamical_correlation, fsvd, ssvd};
use fdars_core::frechet::{frechet_global_reg, wasserstein2_distance};
use fdars_core::fts::{dpca, dpca_reconstruct, functional_acf, stationarity_test};
use fdars_core::helpers::simpsons_weights;
use fdars_core::inference::{oneway_anova_vstat, t_perm_test};
use fdars_core::irreg_fdata::{face_covariance, IrregFdata};
use fdars_core::matrix::FdMatrix;
use fdars_core::metric::{deriv_self, hshift_self, lp_cross, lp_self, LpDomain};
use fdars_core::optimal_design::{design_criterion, DesignCriterion};
use fdars_core::pace_fpca::{pace_fpca, PaceFpcaConfig};
use fdars_core::peer::{lpeer, LambdaChoice, PeerConfig};
use fdars_core::regression::{fdata_to_pc, fdata_to_pls};
use fdars_core::scalar_on_function::fregre_np_mixed;
use fdars_core::scoring::{functional_explained_variance, functional_mae, functional_mse};
use fdars_core::spm::{
    elastic_spm_monitor, elastic_spm_phase1, spe_contributions, spe_multivariate, spe_univariate,
    spm_monitor_partial, spm_phase1, DomainCompletion, ElasticSpmConfig, PartialDomainConfig,
    SpmConfig,
};
use fdars_core::utility::{inner_product, inner_product_matrix};
use fdars_core::warping::psi_to_gam;
use std::f64::consts::PI;

fn even(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1) as f64).collect()
}

/// 41 points: an even grid of 45 points with 4 successive ones missing.
fn gap() -> Vec<f64> {
    let keep = |j: &usize| !(18..22).contains(j);
    (0..45).filter(keep).map(|j| j as f64 / 44.0).collect()
}

/// Grids with at least one negative Simpson weight, and the index of the most negative one.
fn grids() -> Vec<(&'static str, Vec<f64>, usize)> {
    let square = even(41).iter().map(|t| t * t).collect();
    [("gap", gap()), ("square", square)]
        .into_iter()
        .map(|(name, t): (_, Vec<f64>)| {
            let w = simpsons_weights(&t);
            let lowest = (0..t.len()).min_by(|&a, &b| w[a].total_cmp(&w[b]));
            let lowest = lowest.unwrap();
            assert!(w[lowest] < 0.0, "{name}: no negative weight");
            (name, t, lowest)
        })
        .collect()
}

/// `n` curves that differ from 1 only at grid point `at`, by 1, 2, 3, ...
fn spikes(n: usize, m: usize, at: usize) -> FdMatrix {
    let mut data = FdMatrix::zeros(n, m);
    for i in 0..n {
        for j in 0..m {
            data[(i, j)] = if j == at { 2.0 + i as f64 } else { 1.0 };
        }
    }
    data
}

fn smooth(t: &[f64], n: usize) -> FdMatrix {
    let mut data = FdMatrix::zeros(n, t.len());
    for i in 0..n {
        let u = |a: f64| (a * (i as f64 + 0.7)).sin();
        for (j, &t) in t.iter().enumerate() {
            data[(i, j)] = 1.0
                + (1.0 + 0.4 * u(1.3)) * (2.0 * PI * t).sin()
                + 0.5 * u(2.9) * (PI * t).cos()
                + 0.2 * u(4.7) * (3.0 * PI * t).cos();
        }
    }
    data
}

fn assert_positive(values: &[f64], what: &str) {
    assert!(
        values.iter().all(|v| v.is_finite() && *v > 0.0),
        "{what}: {values:?}"
    );
}

/// Entries off the diagonal.
fn off_diagonal(d: &FdMatrix) -> Vec<f64> {
    let n = d.nrows();
    let pairs = (0..n).flat_map(|i| (0..n).map(move |j| (i, j)));
    pairs.filter(|(i, j)| i != j).map(|ij| d[ij]).collect()
}

/// Two bumps of varying height with measurement noise at the last point but one before the gap.
fn noisy_bumps(t: &[f64], at: usize, n: usize) -> FdMatrix {
    let bump = |c: f64, w: f64, t: f64| (-((t - c) / w).powi(2)).exp();
    let mut data = FdMatrix::zeros(n, t.len());
    for i in 0..n {
        let height = 1.0 + 0.2 * (1.3 * i as f64).sin();
        for (j, &t) in t.iter().enumerate() {
            data[(i, j)] = height * (bump(0.3, 0.12, t) + 0.6 * bump(0.72, 0.13, t) + 0.3 * t);
        }
        data[(i, at)] += 0.05 * (4.1 * i as f64 + 1.0).sin();
    }
    data
}

#[test]
fn elastic_spm_on_a_grid_with_a_gap() {
    let (_, t, at) = grids().swap_remove(0);
    assert_eq!(t.len(), 41);
    let mut config = ElasticSpmConfig::default();
    config.spm.ncomp = 1;
    config.monitor_phase = false;
    let data = noisy_bumps(&t, at, 20);
    let chart = elastic_spm_phase1(&data, &t, &config).unwrap();
    assert_positive(&chart.amplitude_chart.spe_phase1, "SPE");
    assert_positive(&[chart.amplitude_chart.spe_limit.ucl], "limit");
    let result = elastic_spm_monitor(&chart, &data, &t).unwrap();
    assert_positive(&result.amplitude.spe, "SPE of new curves");
}

#[test]
fn norms_and_inner_products() {
    for (name, t, at) in grids() {
        let m = t.len();
        let mut data = spikes(3, m, at);
        data.as_mut_slice().iter_mut().for_each(|v| *v -= 1.0);
        for p in [1.0, 1.5, 2.0, 3.0] {
            assert_positive(&norm_lp(&data, &t, p, Dim::One), name);
            let method = NormalizationMethod::CurveLp(p);
            let scaled = normalize_with_argvals(&data, &t, method);
            for norm in norm_lp(&scaled, &t, p, Dim::One) {
                assert!((norm - 1.0).abs() < 1e-12, "{name}: {norm}");
            }
        }
        let row = data.row(0);
        assert!(inner_product(&row, &row, &t) > 0.0, "{name}");
        let gram = inner_product_matrix(&data, &t);
        assert_positive(gram.as_slice(), name);
        // Cauchy-Schwarz holds only for positive weights.
        let curves = smooth(&t, 6);
        let gram = inner_product_matrix(&curves, &t);
        for i in 0..6 {
            for j in 0..6 {
                let bound = gram[(i, i)] * gram[(j, j)];
                assert!(gram[(i, j)].powi(2) <= bound * (1.0 + 1e-12));
            }
        }
    }
}

#[test]
fn norm_of_a_smooth_curve_is_accurate() {
    // ∫ sin²(2πt) dt = 1/2 on [0, 1].
    for (name, t, _) in grids() {
        let values = t.iter().map(|t| (2.0 * PI * t).sin()).collect();
        let data = FdMatrix::from_column_major(values, 1, t.len()).unwrap();
        let norm = norm_lp(&data, &t, 2.0, Dim::One)[0];
        assert!((norm - 0.5_f64.sqrt()).abs() < 0.01, "{name}: {norm}");
    }
}

#[test]
fn distances() {
    for (name, t, at) in grids() {
        let m = t.len();
        let data = spikes(4, m, at);
        let one = || LpDomain::OneD { argvals: &t };
        assert_positive(&off_diagonal(&l2_distance_matrix(&data, &t)), name);
        for p in [1.0, 2.0, 3.0] {
            assert_positive(&off_diagonal(&lp_self(&data, one(), p, &[])), name);
            assert_positive(&off_diagonal(&lp_cross(&data, &data, one(), p, &[])), name);
        }
        assert_positive(&off_diagonal(&hshift_self(&data, &t, 0, Dim::One)), name);
        assert_positive(
            &off_diagonal(&deriv_self(&data, &t, 0, &[], Dim::One)),
            name,
        );

        // Surfaces on t x s that differ along one line of the grid.
        let s = even(5);
        let mut surfaces = FdMatrix::zeros(3, m * 5);
        for i in 0..3 {
            for k in 0..5 {
                surfaces[(i, at + k * m)] = i as f64;
            }
        }
        let two = || LpDomain::TwoD {
            argvals_s: &t,
            argvals_t: &s,
        };
        assert_positive(&off_diagonal(&lp_self(&surfaces, two(), 2.0, &[])), name);
        let cross = lp_cross(&surfaces, &surfaces, two(), 2.0, &[]);
        assert_positive(&off_diagonal(&cross), name);
        let median = geometric_median(&surfaces, &t, Some(&s), 100, 1e-8, Dim::Two);
        assert!((median[at] - 1.0).abs() < 1e-3, "{name}: {}", median[at]);
    }
}

#[test]
fn median_clusters_and_depth() {
    for (name, t, at) in grids() {
        let m = t.len();
        let data = spikes(5, m, at);
        let median = geometric_median(&data, &t, None, 200, 1e-9, Dim::One);
        assert!((median[at] - 4.0).abs() < 1e-3, "{name}: {}", median[at]);

        // Two groups that differ only at the point with the negative weight.
        let mut groups = FdMatrix::zeros(8, m);
        let labels: Vec<usize> = (0..8).map(|i| i % 2).collect();
        for i in 0..8 {
            groups[(i, at)] = 10.0 * labels[i] as f64 + 0.1 * (i / 2) as f64;
        }
        for score in silhouette_score(&groups, &t, &labels) {
            assert!(score > 0.9, "{name}: silhouette {score}");
        }
        assert_positive(&[calinski_harabasz(&groups, &t, &labels)], name);
        let same_groups = |cluster: &[usize]| {
            (0..8).all(|i| (cluster[i] == cluster[0]) == (labels[i] == labels[0]))
        };
        let kmeans = kmeans_fd(&groups, &t, 2, 50, 1e-9, 1).unwrap();
        assert!(same_groups(&kmeans.cluster), "{name}: {:?}", kmeans.cluster);
        assert_positive(&kmeans.withinss, name);
        let predicted = kmeans.predict(&groups, &t).unwrap();
        assert_eq!(predicted, kmeans.cluster);
        let fuzzy = fuzzy_cmeans_fd(&groups, &t, 2, 2.0, 200, 1e-9, 1).unwrap();
        for i in 0..8 {
            let share = fuzzy.membership[(i, 0)].max(fuzzy.membership[(i, 1)]);
            assert!(share > 0.99, "{name}: membership {share}");
        }
        let kernel = fclassif_kernel(&groups, &labels, &t, None, 0.0, 0.0).unwrap();
        assert_eq!(kernel.accuracy, 1.0, "{name}");
        let response: Vec<f64> = labels.iter().map(|&l| l as f64).collect();
        let fit = fregre_np_mixed(&groups, &response, &t, None, 0.05, 0.0).unwrap();
        for (fitted, y) in fit.fitted_values.iter().zip(&response) {
            assert!((fitted - y).abs() < 0.01, "{name}: {fitted} vs {y}");
        }

        let in_unit = |depths: &[f64]| depths.iter().all(|d| (0.0..=1.0).contains(d));
        let depths = functional_spatial(&data, &data, Some(&t), Dim::One);
        assert!(in_unit(&depths), "{name}: {depths:?}");
        assert!(depths[2] > depths[0], "{name}: {depths:?}");
        let depths = kernel_functional_spatial(&data, &data, Some(&t), 0.5, Dim::One);
        assert!(depths[2] > depths[0], "{name}: {depths:?}");
    }
}

#[test]
fn errors_and_test_statistics() {
    for (name, t, at) in grids() {
        let m = t.len();
        let truth = spikes(4, m, at);
        let mut near = truth.clone();
        (0..4).for_each(|i| near[(i, at)] += 5.0);
        assert_positive(&[functional_mse(&truth, &near, &t).unwrap()], name);
        assert_positive(&[functional_mae(&truth, &near, &t).unwrap()], name);
        let score = functional_explained_variance(&truth, &near, &t).unwrap();
        assert!(score < 1.0, "{name}: explained variance {score}");

        assert_positive(&spe_univariate(&truth, &near, &t).unwrap(), name);
        let (vars, fits, args) = ([&truth, &truth], [&near, &near], [&t[..], &t[..]]);
        assert_positive(&spe_multivariate(&vars, &fits, &args).unwrap(), name);
        let parts = spe_contributions(&vars, &fits, &args).unwrap();
        assert_positive(parts.as_slice(), name);

        let test = t_perm_test(&truth, &near, &t, 99, 1).unwrap();
        assert_positive(&[test.statistic], name);
        let mut both = spikes(8, m, at);
        (0..8).for_each(|i| both[(i, at)] += 20.0 * (i % 2) as f64);
        let labels: Vec<usize> = (0..8).map(|i| i % 2).collect();
        let anova = oneway_anova_vstat(&both, &labels, &t).unwrap();
        assert_positive(&[anova.statistic], name);
        assert!(anova.p_value < 0.05, "{name}: p = {}", anova.p_value);
        let stationary = stationarity_test(&spikes(12, m, at), &t, 99, 1).unwrap();
        assert_positive(&[stationary.statistic], name);
        assert!(stationary.p_value < 0.05, "{name}");
    }
}

/// Decompositions that take `sqrt(w)`: compared with the same analysis on an even grid.
#[test]
fn weighted_decompositions() {
    let fine = even(61);
    let fine_data = smooth(&fine, 40);
    for (name, t, _) in grids() {
        let data = smooth(&t, 40);
        let close = |a: f64, b: f64, what: &str| {
            assert!((a / b - 1.0).abs() < 0.03, "{name} {what}: {a} vs {b}");
        };
        let reference = ssvd(&fine_data, 2, &fine, 0.0).unwrap();
        let result = ssvd(&data, 2, &t, 0.0).unwrap();
        let cross = fsvd(&data, &t, &data, &t, 2).unwrap();
        let cross_reference = fsvd(&fine_data, &fine, &fine_data, &fine, 2).unwrap();
        for k in 0..2 {
            close(
                result.singular_values[k],
                reference.singular_values[k],
                "ssvd",
            );
            close(
                cross.singular_values[k],
                cross_reference.singular_values[k],
                "fsvd",
            );
        }
        let shifted: Vec<f64> = data.as_slice().iter().map(|v| v * 2.0 + 1.0).collect();
        let shifted = FdMatrix::from_column_major(shifted, 40, t.len()).unwrap();
        let r = dynamical_correlation(&data, &shifted, &t).unwrap();
        assert!((r - 1.0).abs() < 1e-9, "{name}: {r}");

        let dynamic = dpca(&data, &t, 2, None, None).unwrap();
        let reference = dpca(&fine_data, &fine, 2, None, None).unwrap();
        for (a, b) in dynamic.eigenvalues[0].iter().zip(&reference.eigenvalues[0]) {
            assert!((a - b).abs() < 0.03 * reference.eigenvalues[0][0].max(*b));
        }
        let errors = dpca_reconstruct(&data, &t, &dynamic).unwrap();
        assert_positive(&errors.reconstruction_error, name);
        let acf = functional_acf(&data, &t, Some(3), 200, 0.95, 1).unwrap();
        let reference = functional_acf(&fine_data, &fine, Some(3), 200, 0.95, 1).unwrap();
        for (a, b) in acf.acf.iter().zip(&reference.acf) {
            close(*a, *b, "acf");
        }
        close(acf.upper_band[0], reference.upper_band[0], "acf band");
    }
}

#[test]
fn sparse_methods() {
    for (name, t, _) in grids() {
        let data = smooth(&t, 30);
        let times: Vec<Vec<f64>> = (0..30)
            .map(|i| t.iter().skip(i % 2).step_by(2).copied().collect())
            .collect();
        let values: Vec<Vec<f64>> = (0..30)
            .map(|i| data.row(i).into_iter().skip(i % 2).step_by(2).collect())
            .collect();
        let sparse = IrregFdata::from_lists(&times, &values);
        let config = PaceFpcaConfig {
            ncomp: 2,
            bandwidth: 0.1,
            sigma2: 0.01,
            work_grid: t.clone(),
            ..PaceFpcaConfig::default()
        };
        let model = pace_fpca(&sparse, &config).unwrap();
        assert_positive(&model.eigenvalues, name);
        let loss = |points: &[usize]| {
            design_criterion(&model, points, DesignCriterion::Trajectory).unwrap()
        };
        let (none, some) = (loss(&[]), loss(&[5, 20, 35]));
        // Without observations the loss is the total variance.
        assert!((none / model.eigenvalues.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert!(some > 0.0 && some < none, "{name}: {some} vs {none}");

        let cov = face_covariance(&sparse, &t, 0.1).unwrap();
        for i in 0..t.len() {
            assert!(cov[(i, i)] > 0.0, "{name}: variance {}", cov[(i, i)]);
        }
    }
}

/// Scores and coefficients are used with the weights that produced them.
#[test]
fn weights_agree_with_those_of_the_principal_components() {
    for (name, t, _) in grids() {
        let data = smooth(&t, 40);
        let mut config = SpmConfig::default();
        config.ncomp = 2;
        let chart = spm_phase1(&data, &t, &config).unwrap();
        // Everything observed: the partial projection is the full one.
        let new = data.row(3);
        let scores = |completion| {
            let mut partial = PartialDomainConfig::default();
            partial.ncomp = 2;
            partial.completion = completion;
            let result = spm_monitor_partial(&chart, &new, &t, t.len(), &partial).unwrap();
            result.scores
        };
        let full = scores(DomainCompletion::ZeroPad);
        for (a, b) in scores(DomainCompletion::PartialProjection)
            .iter()
            .zip(&full)
        {
            assert!((a - b).abs() < 1e-10, "{name}: {a} vs {b}");
        }

        // The response is a function of the scores, so the fit is exact without a penalty.
        let fpca = fdata_to_pc(&data, 3, &t).unwrap();
        let y: Vec<f64> = (0..40)
            .map(|i| 1.0 + 2.0 * fpca.scores[(i, 0)] - 3.0 * fpca.scores[(i, 2)])
            .collect();
        let mut config = PeerConfig::default();
        config.lambda = LambdaChoice::Fixed(1e-12);
        let subjects: Vec<usize> = (0..40).map(|i| i / 4).collect();
        let fit = lpeer(&data, &y, &t, &subjects, &config).unwrap();
        for (fitted, y) in fit.fitted_values.iter().zip(&y) {
            assert!((fitted - y).abs() < 1e-3, "{name}: {fitted} vs {y}");
        }
        let predicted = fit.predict(&data, &t).unwrap();
        for (a, b) in predicted.iter().zip(&fit.fitted_values) {
            assert!((a - b).abs() < 1e-9, "{name}: {a} vs {b}");
        }

        let pls = fdata_to_pls(&data, &y, 2, &t).unwrap();
        assert_positive(&pls.integration_weights, name);
    }
}

fn normal(t: &[f64], mean: f64, sd: f64) -> Vec<f64> {
    let raw: Vec<f64> = (t.iter())
        .map(|t| (-0.5 * ((t - mean) / sd).powi(2)).exp() + 1e-9)
        .collect();
    normalize_density(&raw, t).unwrap()
}

#[test]
fn densities_with_known_answers() {
    // Bounds between the errors with Simpson's running integral and those without it.
    let (_, t, at) = grids().swap_remove(0);
    let error = |x: &[f64], y: &[f64]| {
        let pairs = x.iter().zip(y).map(|(x, y)| (x - y).abs());
        pairs.fold(0.0, f64::max)
    };
    let narrow = normal(&t, t[at], 0.1);
    let shifted = normal(&t, t[at] + 0.1, 0.1);
    let distance = wasserstein2_distance(&narrow, &shifted, &t).unwrap();
    assert!((distance - 0.1).abs() < 0.003, "W2 = {distance}");

    // The barycenter of equal densities, and a regression on them, give the density back.
    let mut same = FdMatrix::zeros(3, t.len());
    for i in 0..3 {
        for j in 0..t.len() {
            same[(i, j)] = narrow[j];
        }
    }
    let mean = wasserstein_barycenter(&same, &t, None).unwrap();
    let x = FdMatrix::from_column_major(vec![0.0, 0.5, 1.0], 3, 1).unwrap();
    let fit = frechet_global_reg(&x, &same, &t, &x).unwrap();
    for density in [mean, fit.predicted.row(1)] {
        let error = error(&narrow, &density);
        assert!(error < 0.8, "{error} for a density of height 4");
    }

    let wide = normal(&t, t[at], 0.2);
    let psi = lqd_transform(&wide, &t, Some(201)).unwrap();
    let back = inverse_lqd(&psi, &even(201), &t).unwrap();
    let error = error(&wide, &back);
    assert!(error < 0.25, "round trip {error} for a density of height 2");
}

#[test]
fn warp_from_psi() {
    // gamma = t + 0.9 sin(2 pi t) / (2 pi), psi = sqrt(1 + 0.9 cos(2 pi t)).
    for (name, t, _) in grids() {
        let psi: Vec<f64> = (t.iter())
            .map(|t| (1.0 + 0.9 * (2.0 * PI * t).cos()).sqrt())
            .collect();
        for (g, t) in psi_to_gam(&psi, &t).iter().zip(&t) {
            let expected = t + 0.9 * (2.0 * PI * t).sin() / (2.0 * PI);
            assert!(
                (g - expected).abs() < 0.005,
                "{name} {t}: {g} vs {expected}"
            );
        }
    }
    // All mass at the point with the negative weight.
    for (name, t, at) in grids() {
        let psi: Vec<f64> = (0..t.len()).map(|j| f64::from(u8::from(j == at))).collect();
        let gamma = psi_to_gam(&psi, &t);
        assert_eq!(gamma[t.len() - 1], 1.0, "{name}: {gamma:?}");
        assert!(
            (at == 0 || gamma[at] > 0.0) && gamma[at + 1] == 1.0,
            "{name}: {gamma:?}"
        );
    }
}

/// Uses positive weights since GH #139.
#[test]
fn elastic_distance_stays_finite() {
    for (name, t, at) in grids() {
        let data = spikes(2, t.len(), at);
        let d = elastic_distance(&data.row(0), &data.row(1), &t, 0.0);
        assert!(d.is_finite() && d >= 0.0, "{name}: {d}");
    }
}
