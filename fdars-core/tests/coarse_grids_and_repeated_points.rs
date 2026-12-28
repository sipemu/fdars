//! Clusters on coarse grids, repeated grid points in control charts, covariate rows and spline orders (GH #172).

use fdars_core::basis::ProjectionBasisType;
use fdars_core::gmm::{gmm_cluster, gmm_on_grid, predict_gmm, CovType, GmmFitResult};
use fdars_core::matrix::FdMatrix;
use fdars_core::smooth_basis::smooth_monotone;
use fdars_core::spm::contrib::spe_contributions;
use fdars_core::spm::frcc::{frcc_phase1, FrccConfig};
use fdars_core::spm::phase::{mf_spm_phase1, spm_phase1, SpmConfig};
use fdars_core::spm::stats::spe_univariate;
use fdars_core::FdarError;

fn grid(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1) as f64).collect()
}

/// Reproducible values in (-1, 1).
fn noise(i: usize, k: usize) -> f64 {
    let mut z = (i as u64 * 1009 + k as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

fn curves(n: usize, t: &[f64], f: impl Fn(usize, f64) -> f64) -> FdMatrix {
    let values = t.iter().flat_map(|&t| (0..n).map(move |i| (i, t)));
    FdMatrix::from_column_major(values.map(|(i, t)| f(i, t)).collect(), n, t.len()).unwrap()
}

fn parameter<T: std::fmt::Debug>(result: Result<T, FdarError>) -> (&'static str, String) {
    match result {
        Err(FdarError::InvalidParameter { parameter, message }) => (parameter, message),
        other => panic!("expected InvalidParameter, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Gaussian mixtures
// ---------------------------------------------------------------------------

const N: usize = 150;

/// Three groups with peaks of different height. Few Fourier functions cannot represent the peak or the trend.
fn group_curve(i: usize, t: f64) -> f64 {
    let c = |k: usize| 0.3 * noise(i, k);
    let peak = (-((t - 0.5) / 0.1).powi(2)).exp();
    (i % 3) as f64 * peak
        + 3.0 * t * t
        + c(1)
        + c(2) * t
        + c(3) * (7.0 * t).sin()
        + c(4) * (11.0 * t).cos()
}

fn fit(
    x: &FdMatrix,
    t: &[f64],
    covariates: Option<&FdMatrix>,
    nbasis: usize,
    basis: ProjectionBasisType,
) -> Result<GmmFitResult, FdarError> {
    let cov = CovType::Full;
    let fit = gmm_cluster(
        x,
        t,
        covariates,
        &[3],
        nbasis,
        basis,
        cov,
        1.0,
        200,
        1e-8,
        3,
        1,
        false,
    );
    fit.map(|f| f.best)
}

#[test]
fn clusters_on_a_coarse_grid() {
    let t = grid(41);
    let x = curves(N, &t, group_curve);
    let wrong = |fit: &GmmFitResult, train: &GmmFitResult, m: usize, nbasis, basis| {
        let g = grid(m);
        let new = curves(N, &g, |i, t| group_curve(i + 300, t));
        let (labels, _) =
            predict_gmm(&new, &g, None, fit, nbasis, basis, 1.0, CovType::Full).unwrap();
        (0..N)
            .filter(|&i| labels[i] != train.cluster[i % 3])
            .count()
    };
    let mut without = 0;
    let basis = ProjectionBasisType::Fourier;
    for nbasis in [5, 7] {
        let train = fit(&x, &t, None, nbasis, basis).unwrap();
        // The training groups are found.
        assert!((0..N).all(|i| train.cluster[i] == train.cluster[i % 3]));
        for m in [nbasis + 1, nbasis + 3, 10] {
            let g = grid(m);
            let on_grid =
                gmm_on_grid(&train, &x, &t, None, &g, nbasis, basis, 1.0, CovType::Full).unwrap();
            assert!(on_grid.coefficients_determined);
            without += wrong(&train, &train, m, nbasis, basis);
            let left = wrong(&on_grid, &train, m, nbasis, basis);
            assert!(left <= 1, "{nbasis} functions, {m} points: {left} wrong");
        }
        // Three points do not determine the coefficients, and the result says so.
        let few = gmm_on_grid(
            &train,
            &x,
            &t,
            None,
            &grid(3),
            nbasis,
            basis,
            1.0,
            CovType::Full,
        );
        assert!(!few.unwrap().coefficients_determined);
        // Nothing to do on the training grid.
        let same = gmm_on_grid(&train, &x, &t, None, &t, nbasis, basis, 1.0, CovType::Full);
        let same = same.unwrap();
        assert_eq!(
            (same.means, same.covariances),
            (train.means, train.covariances)
        );
    }
    assert!(without >= 30, "{without}");
}

#[test]
fn the_mixture_for_another_grid_needs_the_training_data() {
    let t = grid(41);
    let x = curves(N, &t, group_curve);
    let basis = ProjectionBasisType::Fourier;
    let train = fit(&x, &t, None, 5, basis).unwrap();
    let run = |x: &FdMatrix, t: &[f64], g: &[f64], nbasis| {
        gmm_on_grid(&train, x, t, None, g, nbasis, basis, 1.0, CovType::Full)
    };
    let fewer = curves(N - 1, &t, group_curve);
    assert!(matches!(
        run(&fewer, &t, &grid(8), 5),
        Err(FdarError::InvalidDimension { .. })
    ));
    assert!(matches!(
        run(&x, &t, &grid(8), 7),
        Err(FdarError::InvalidDimension { .. })
    ));
    let twice: Vec<f64> = t.iter().map(|t| 2.0 * t).collect();
    assert_eq!(parameter(run(&x, &twice, &grid(8), 5)).0, "argvals");
    assert_eq!(parameter(run(&x, &t, &[], 5)).0, "argvals");
    for g in [vec![0.0, 0.5, 0.4, 1.0], vec![0.0, f64::NAN, 0.5, 1.0]] {
        assert!(run(&x, &t, &g, 5).is_err());
    }
    // Half of the domain is not enough.
    assert!(run(&x, &t, &[0.0, 0.1, 0.2, 0.3, 0.4, 0.5], 5).is_err());
    let mut bad = x.clone();
    bad[(3, 4)] = f64::NAN;
    assert_eq!(parameter(run(&bad, &t, &grid(8), 5)).0, "data");
}

/// Too few rows panicked.
#[test]
fn gmm_cluster_checks_the_rows_of_the_covariates() {
    let t = grid(21);
    let x = curves(N, &t, group_curve);
    let basis = ProjectionBasisType::Bspline;
    for rows in [0, 1, N - 1, N + 1] {
        let z = FdMatrix::zeros(rows, 1);
        let result = fit(&x, &t, Some(&z), 5, basis);
        assert!(
            matches!(
                result,
                Err(FdarError::InvalidDimension {
                    parameter: "covariates",
                    ..
                })
            ),
            "{rows} rows"
        );
    }
}

// ---------------------------------------------------------------------------
// Repeated grid points in control charts
// ---------------------------------------------------------------------------

fn wavy(i: usize, t: f64) -> f64 {
    (0..5)
        .map(|k| noise(i, k) * ((k + 1) as f64 * 2.0 * t).sin())
        .sum()
}

/// The message was that of a failed SVD, and for the last of an even number of points there was none.
#[test]
fn charts_of_one_variable_name_the_repeated_point() {
    for m in [20, 21] {
        for at in [0, 7, m - 2] {
            let mut t = grid(m);
            t[at + 1] = t[at];
            let x = curves(60, &t, wavy);
            let (name, message) = parameter(spm_phase1(&x, &t, &SpmConfig::default()));
            assert_eq!(name, "argvals");
            assert!(message.contains(&format!("index {at}")), "{message}");
            let z = curves(60, &[0.0], |i, _| noise(i, 9));
            let mut config = FrccConfig::default();
            config.min_r_squared = -1e9;
            assert_eq!(parameter(frcc_phase1(&x, &z, &t, &config)).0, "argvals");
        }
    }
}

#[test]
fn charts_of_several_variables_name_the_point_without_weight() {
    let clean = grid(21);
    let mut config = SpmConfig::default();
    config.ncomp = 2;
    let run = |t: &[f64]| {
        let (x, y) = (curves(60, t, wavy), curves(60, &clean, wavy));
        mf_spm_phase1(&[&x, &y], &[t, &clean], &config)
    };
    let mut inside = clean.clone();
    inside[8] = inside[7];
    assert!(run(&inside).is_ok());
    let mut start = clean.clone();
    start[1] = start[0];
    let mut end = clean.clone();
    end[19] = end[20];
    for (t, index) in [(start, "index 0"), (end, "index 20")] {
        let (name, message) = parameter(run(&t));
        assert_eq!(name, "argvals_list");
        assert!(message.contains(index), "{message}");
        assert!(message.contains("twice"), "{message}");
    }
}

/// They were NaN, while the SPE of the same curves was right.
#[test]
fn contributions_to_the_spe_with_a_repeated_point() {
    let mut t = grid(21);
    t[8] = t[7];
    let x = curves(4, &t, wavy);
    let zero = FdMatrix::zeros(4, 21);
    let spe = spe_univariate(&x, &zero, &t).unwrap();
    let parts = spe_contributions(&[&x], &[&zero], &[&t]).unwrap();
    for i in 0..4 {
        assert!(spe[i] > 0.0);
        assert!((parts[(i, 0)] / spe[i] - 1.0).abs() < 1e-12);
    }
}

// ---------------------------------------------------------------------------
// smooth_monotone
// ---------------------------------------------------------------------------

/// Splines of order 1 and 2 have no second derivative: `lambda` had no effect.
#[test]
fn a_penalty_needs_splines_with_a_second_derivative() {
    let t = grid(31);
    let y: Vec<f64> = (0..31).map(|j| t[j] + 0.05 * noise(j, 0)).collect();
    for order in [1, 2] {
        assert!(smooth_monotone(&y, &t, 6, order, 0.0, 50).is_ok());
        for lambda in [1e-300, 1.0, 1e6] {
            let result = smooth_monotone(&y, &t, 6, order, lambda, 50);
            assert_eq!(parameter(result).0, "order");
        }
    }
    assert!(smooth_monotone(&y, &t, 6, 3, 1.0, 50).is_ok());
}
