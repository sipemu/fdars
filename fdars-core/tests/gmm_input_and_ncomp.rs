//! NaN and infinite features in the Gaussian mixture, and the number of components that `fclassif_cv` reports
//! (GH #150).

use fdars_core::basis::projection::ProjectionBasisType;
use fdars_core::classification::fclassif_cv;
use fdars_core::error::FdarError;
use fdars_core::gmm::{gmm_cluster, gmm_em, CovType, GmmClusterResult};
use fdars_core::matrix::FdMatrix;

fn parameter<T: std::fmt::Debug>(result: Result<T, FdarError>) -> &'static str {
    match result.unwrap_err() {
        FdarError::InvalidParameter { parameter, .. } => parameter,
        other => panic!("{other}"),
    }
}

const BAD: [f64; 3] = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];

/// All rows went to cluster 0, with a log-likelihood of 0, and the fit counted as converged.
#[test]
fn gmm_em_rejects_features_that_are_not_finite() {
    let features: Vec<Vec<f64>> = (0..20)
        .map(|i| {
            vec![
                f64::from(i % 2) * 10.0 + 0.1 * f64::from(i),
                f64::from(i * 7 % 5),
            ]
        })
        .collect();
    for cov_type in [CovType::Full, CovType::Diagonal] {
        let fit = gmm_em(&features, 2, cov_type, 100, 1e-6, 1).unwrap();
        assert!((0..20).all(|i| (fit.cluster[i] == fit.cluster[0]) == (i % 2 == 0)));
        for value in BAD {
            for (i, j) in [(0, 0), (7, 1), (19, 1)] {
                let mut bad = features.clone();
                bad[i][j] = value;
                assert_eq!(
                    parameter(gmm_em(&bad, 2, cov_type, 100, 1e-6, 1)),
                    "features"
                );
            }
        }
    }
}

fn cluster(
    data: &FdMatrix,
    covariates: Option<&FdMatrix>,
    weight: f64,
) -> Result<GmmClusterResult, FdarError> {
    let t: Vec<f64> = (0..15).map(|j| f64::from(j) / 14.0).collect();
    let (basis, cov) = (ProjectionBasisType::Bspline, CovType::Diagonal);
    gmm_cluster(
        data,
        &t,
        covariates,
        &[2],
        5,
        basis,
        cov,
        weight,
        50,
        1e-6,
        2,
        1,
        false,
    )
}

#[test]
fn gmm_cluster_names_the_input_that_is_not_finite() {
    let mut x = FdMatrix::zeros(20, 15);
    let mut z = FdMatrix::zeros(20, 1);
    for i in 0..20 {
        z[(i, 0)] = (i % 3) as f64;
        for j in 0..15 {
            x[(i, j)] = (i % 2) as f64 * 5.0 + ((i * 3 + j) as f64).sin();
        }
    }
    assert!(cluster(&x, Some(&z), 1.0).is_ok());
    for value in BAD {
        let (mut bad_x, mut bad_z) = (x.clone(), z.clone());
        bad_x[(3, 4)] = value;
        bad_z[(3, 0)] = value;
        assert_eq!(parameter(cluster(&bad_x, None, 1.0)), "data");
        assert_eq!(parameter(cluster(&x, Some(&bad_z), 1.0)), "covariates");
        assert_eq!(parameter(cluster(&x, Some(&z), value)), "cov_weight");
        // Without covariates the weight is not used.
        let unused = cluster(&x, None, value).unwrap().best.membership;
        assert_eq!(unused, cluster(&x, None, 1.0).unwrap().best.membership);
    }
    // Finite input whose product is infinite.
    z[(3, 0)] = 1e200;
    assert_eq!(parameter(cluster(&x, Some(&z), 1e200)), "features");
}

/// 50 components were reported for 5 points. Running with the reported number gives the same result.
#[test]
fn cv_reports_components_that_exist() {
    let t = [0.0, 0.25, 0.5, 0.75, 1.0];
    for (n, points, nfold, most) in [
        (11, 5, 3, 5),
        (11, 5, 11, 5),
        (5, 5, 2, 3),
        (6, 5, 2, 3),
        (9, 3, 3, 3),
    ] {
        let mut x = FdMatrix::zeros(n, points);
        for i in 0..n {
            for j in 0..points {
                x[(i, j)] = (i % 2) as f64 * 3.0 + ((i * i * 7 + j * (i + 3)) as f64).sin();
            }
        }
        let y: Vec<usize> = (0..n).map(|i| i % 2).collect();
        let run = |method, ncomp| fclassif_cv(&x, &t[..points], &y, None, method, ncomp, nfold, 7);
        for method in ["lda", "knn"] {
            for ncomp in [1, 2, 50] {
                let r = run(method, ncomp).unwrap();
                assert_eq!(r.best_ncomp, ncomp.min(most), "{n}, {nfold}, {method}");
                assert_eq!(run(method, r.best_ncomp).unwrap(), r);
            }
        }
        // No components.
        for method in ["kernel", "dd"] {
            assert_eq!(run(method, 50).unwrap().best_ncomp, 50);
        }
    }
}
