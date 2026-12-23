//! Non-finite input must never hang an SVD / symmetric eigendecomposition (GH #115).
//!
//! nalgebra iterates until convergence without an iteration limit, and a NaN never
//! converges. Every public function that can feed a non-finite value into a
//! decomposition is called here with NaN, +Inf and -Inf. It must return an error, or
//! its documented failure value where it has no `Result`.
//!
//! Each call runs on its own thread with a deadline, so a regression fails one test
//! instead of blocking the suite.

// `#[non_exhaustive]` configs cannot be built with struct syntax from here.
#![allow(clippy::field_reassign_with_default)]

use fdars_core::alignment::{KarcherMeanResult, KarcherMeanResultNd};
use fdars_core::basis::{
    fourier_fit, pspline_fit, select_basis_auto, select_fourier_nbasis_gcv, ProjectionBasisType,
};
use fdars_core::detrend::{
    auto_detrend, decompose_additive, decompose_multiplicative, detrend_polynomial,
};
use fdars_core::frechet::{MetricSpace, SpdMatrixSpace, SpdMetric};
use fdars_core::inference::{permdisp_with, PermdispType};
use fdars_core::metric::{pca_cross, pca_self};
use fdars_core::seasonal::{ssa, ssa_fdata, ssa_seasonality};
use fdars_core::spm::mfpca::{mfpca, MfpcaConfig};
use fdars_core::*;
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::time::Duration;

const BAD: [f64; 3] = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
const DEADLINE: Duration = Duration::from_secs(30);
const N: usize = 14;
const M: usize = 21;

// ─── Harness ─────────────────────────────────────────────────────────────────

/// Run `f` on its own thread; panic (without joining) if it does not return in time.
fn within_deadline<T: Send + 'static>(what: &str, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    match rx.recv_timeout(DEADLINE) {
        Ok(v) => v,
        Err(RecvTimeoutError::Timeout) => panic!("{what}: HANG (> {DEADLINE:?})"),
        Err(RecvTimeoutError::Disconnected) => panic!("{what}: PANIC"),
    }
}

/// `f(bad)` must return an error for NaN, +Inf and -Inf, and `f(0.25)` must succeed
/// (so the error is caused by the non-finite value and not by the set-up).
fn assert_rejects<T: Send + 'static>(what: &str, f: fn(f64) -> Result<T, FdarError>) {
    let clean = within_deadline(&format!("{what}(finite)"), move || f(0.25));
    if let Err(e) = clean {
        panic!("{what}: finite input must succeed, got {e}");
    }
    assert_rejects_only(what, f);
}

fn assert_rejects_only<T: Send + 'static>(what: &str, f: fn(f64) -> Result<T, FdarError>) {
    for bad in BAD {
        let label = format!("{what}({bad})");
        assert!(
            within_deadline(&label, move || f(bad)).is_err(),
            "{label}: expected an error, got Ok"
        );
    }
}

/// [`assert_rejects`] for functions whose failure value is `None`.
fn assert_none<T: Send + 'static>(what: &str, f: fn(f64) -> Option<T>) {
    let clean = within_deadline(&format!("{what}(finite)"), move || f(0.25).is_some());
    assert!(clean, "{what}: finite input must succeed");
    for bad in BAD {
        let label = format!("{what}({bad})");
        assert!(
            within_deadline(&label, move || f(bad).is_none()),
            "{label}: expected None"
        );
    }
}

// ─── Data ────────────────────────────────────────────────────────────────────

fn grid(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1) as f64).collect()
}

/// Full-rank deterministic curves (smooth part + LCG noise) with `v` at (2, m/2).
fn curves_nm(n: usize, m: usize, v: f64) -> FdMatrix {
    let t = grid(m);
    let mut state = 7u64;
    let mut x = FdMatrix::zeros(n, m);
    for i in 0..n {
        let a = 1.0 + 0.1 * i as f64;
        for (j, &tj) in t.iter().enumerate() {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let noise = (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
            x[(i, j)] = a * (6.0 * tj + 0.2 * i as f64).sin() + 0.2 * noise;
        }
    }
    x[(2, m / 2)] = v;
    x
}

fn curves(v: f64) -> FdMatrix {
    curves_nm(N, M, v)
}

/// The unit grid with `v` in place of the interior point `M / 2` (kept when `v` is the
/// "finite" marker, so that the grid stays increasing).
fn bad_grid(v: f64) -> Vec<f64> {
    let mut t = grid(M);
    if !v.is_finite() {
        t[M / 2] = v;
    }
    t
}

fn response() -> Vec<f64> {
    (0..N).map(|i| (i as f64 * 0.7).sin()).collect()
}

fn response_with(v: f64) -> Vec<f64> {
    let mut y = response();
    y[1] = v;
    y
}

fn karcher() -> KarcherMeanResult {
    karcher_mean(&curves(0.25), &grid(M), 3, 1e-3, 0.0)
}

fn karcher_bad_amplitude(v: f64) -> KarcherMeanResult {
    let mut km = karcher();
    km.aligned_data[(2, M / 2)] = v;
    km.aligned_srsfs = None;
    km
}

fn karcher_bad_phase(v: f64) -> KarcherMeanResult {
    let mut km = karcher();
    if !v.is_finite() {
        km.gammas[(2, M / 2)] = v;
    }
    km
}

fn sparse(v: f64) -> irreg_fdata::IrregFdata {
    let t = grid(M);
    let x = curves(v);
    let args = vec![t; N];
    let vals: Vec<Vec<f64>> = (0..N).map(|i| x.row(i)).collect();
    irreg_fdata::IrregFdata::from_lists(&args, &vals)
}

// ─── FPCA and models built on it ─────────────────────────────────────────────

#[test]
fn fdata_to_pc_rejects() {
    assert_rejects("fdata_to_pc data", |v| fdata_to_pc(&curves(v), 3, &grid(M)));
    assert_rejects("fdata_to_pc argvals", |v| {
        fdata_to_pc(&curves(0.25), 3, &bad_grid(v))
    });
}

/// The shape of the reproducer in GH #115.
#[test]
fn fdata_to_pc_issue_115_shape() {
    assert_rejects("fdata_to_pc 80x101", |v| {
        fdata_to_pc(&curves_nm(80, 101, v), 3, &grid(101))
    });
}

/// Finite input can still produce a non-finite matrix: a decreasing grid has negative
/// quadrature weights (sqrt = NaN), and huge values overflow the column sums.
#[test]
fn fdata_to_pc_rejects_values_that_become_nonfinite() {
    let r = within_deadline("fdata_to_pc decreasing grid", || {
        let mut t = grid(M);
        t.reverse();
        fdata_to_pc(&curves(0.25), 3, &t)
    });
    assert!(r.is_err());
    let r = within_deadline("fdata_to_pc overflow", || {
        let x = curves(0.25).as_slice().iter().map(|v| v * 1e308).collect();
        let mut x = FdMatrix::from_column_major(x, N, M).unwrap();
        for i in 0..N {
            x[(i, 3)] = 1.7e308;
        }
        fdata_to_pc(&x, 3, &grid(M))
    });
    assert!(r.is_err());
}

#[test]
fn fdata_to_pc_error_names_the_cause() {
    let r = within_deadline("fdata_to_pc", || {
        fdata_to_pc(&curves(f64::NAN), 3, &grid(M))
    });
    let e = r.unwrap_err();
    assert!(e.to_string().contains("non-finite"), "{e}");
}

#[test]
fn fregre_lm_rejects() {
    assert_rejects("fregre_lm", |v| fregre_lm(&curves(v), &response(), None, 3));
    assert_rejects("fregre_lm auto ncomp", |v| {
        fregre_lm(&curves(v), &response(), None, 0)
    });
    assert_rejects("fregre_lm y", |v| {
        fregre_lm(&curves(0.25), &response_with(v), None, 3)
    });
    assert_rejects("fregre_lm covariates", |v| {
        let z = FdMatrix::from_column_major(response_with(v), N, 1).unwrap();
        fregre_lm(&curves(0.25), &response(), Some(&z), 3)
    });
}

#[test]
fn ssvd_and_fsvd_reject() {
    assert_rejects("ssvd smoothed", |v| ssvd(&curves(v), 2, &grid(M), 0.1));
    assert_rejects("ssvd dense", |v| ssvd(&curves(v), 2, &grid(M), 0.0));
    assert_rejects("fsvd x", |v| {
        fsvd(&curves(v), &grid(M), &curves(0.25), &grid(M), 2)
    });
    assert_rejects("fsvd y", |v| {
        fsvd(&curves(0.25), &grid(M), &curves(v), &grid(M), 2)
    });
}

#[test]
fn mfpca_rejects() {
    for weighted in [true, false] {
        for bad in BAD {
            let r = within_deadline("mfpca", move || {
                let (a, b) = (curves(0.25), curves(bad));
                let mut cfg = MfpcaConfig::default();
                cfg.ncomp = 2;
                cfg.weighted = weighted;
                mfpca(&[&a, &b], &cfg)
            });
            assert!(r.is_err(), "mfpca({bad}, weighted = {weighted})");
        }
    }
}

#[test]
fn pace_and_face_reject() {
    assert_rejects("pace_fpca", |v| {
        let mut cfg = PaceFpcaConfig::default();
        cfg.ncomp = 2;
        cfg.bandwidth = 0.2;
        cfg.sigma2 = 0.01;
        cfg.work_grid = grid(11);
        pace_fpca(&sparse(v), &cfg)
    });
    assert_rejects("face_covariance", |v| {
        face_covariance(&sparse(v), &grid(11), 0.2)
    });
}

#[test]
fn pca_semimetrics_reject() {
    assert_rejects("pca_self", |v| pca_self(&curves(v), 2, Dim::One));
    assert_rejects("pca_cross", |v| {
        pca_cross(&curves(v), &curves(0.25), 2, Dim::One)
    });
}

// ─── Elastic FPCA and regression ─────────────────────────────────────────────

#[test]
fn elastic_fpca_rejects() {
    assert_rejects("vert_fpca", |v| {
        vert_fpca(&karcher_bad_amplitude(v), &grid(M), 2)
    });
    assert_rejects("horiz_fpca", |v| {
        horiz_fpca(&karcher_bad_phase(v), &grid(M), 2)
    });
    assert_rejects("joint_fpca amplitude", |v| {
        joint_fpca(&karcher_bad_amplitude(v), &grid(M), 2, None)
    });
    assert_rejects("joint_fpca phase", |v| {
        joint_fpca(&karcher_bad_phase(v), &grid(M), 2, None)
    });
    assert_rejects("joint_fpca balance_c", |v| {
        joint_fpca(&karcher(), &grid(M), 2, Some(v))
    });
}

#[test]
fn elastic_fpca_from_alignment_rejects() {
    assert_rejects("vert_fpca_from_alignment", |v| {
        vert_fpca_from_alignment(&curves(v), None, &grid(M), 2)
    });
    assert_rejects("horiz_fpca_from_alignment", |v| {
        horiz_fpca_from_alignment(&karcher_bad_phase(v).gammas, &grid(M), 2)
    });
    assert_rejects("joint_fpca_from_alignment auto C", |v| {
        joint_fpca_from_alignment(&curves(v), None, &karcher().gammas, &grid(M), 2, None)
    });
    assert_rejects("joint_fpca_from_alignment fixed C", |v| {
        joint_fpca_from_alignment(&curves(v), None, &karcher().gammas, &grid(M), 2, Some(1.0))
    });
}

#[test]
fn joint_gauss_model_rejects() {
    assert_rejects("joint_gauss_model balance_c", |v| {
        joint_gauss_model(&karcher(), &grid(M), 2, 3, v, 1)
    });
    assert_rejects("joint_gauss_model data", |v| {
        joint_gauss_model(&karcher_bad_amplitude(v), &grid(M), 2, 3, 1.0, 1)
    });
}

#[test]
fn elastic_regressions_reject() {
    assert_rejects("elastic_regression", |v| {
        elastic_regression(&curves(v), &response(), &grid(M), 5, 0.1, 2, 1e-3)
    });
    assert_rejects("elastic_regression y", |v| {
        elastic_regression(&curves(0.25), &response_with(v), &grid(M), 5, 0.1, 2, 1e-3)
    });
    assert_rejects("elastic_pcr y", |v| {
        let y = response_with(v);
        elastic_pcr(
            &curves(0.25),
            &y,
            &grid(M),
            2,
            PcaMethod::Joint,
            0.0,
            2,
            1e-3,
        )
    });
    assert_rejects("elastic_pcr vertical", |v| {
        let y = response();
        elastic_pcr(
            &curves(v),
            &y,
            &grid(M),
            2,
            PcaMethod::Vertical,
            0.0,
            2,
            1e-3,
        )
    });
    assert_rejects("elastic_pcr horizontal", |v| {
        let y = response();
        elastic_pcr(
            &curves(v),
            &y,
            &grid(M),
            2,
            PcaMethod::Horizontal,
            0.0,
            2,
            1e-3,
        )
    });
}

fn shape_config(index_method: IndexMethod) -> ScalarOnShapeConfig {
    let mut cfg = ScalarOnShapeConfig::default();
    cfg.nbasis = 5;
    cfg.max_iter_outer = 2;
    cfg.max_iter_inner = 2;
    cfg.index_method = index_method;
    cfg
}

#[test]
fn scalar_on_shape_rejects() {
    assert_rejects("scalar_on_shape identity", |v| {
        let cfg = shape_config(IndexMethod::Identity);
        scalar_on_shape(&curves(v), &response(), &grid(M), &cfg)
    });
    assert_rejects("scalar_on_shape y", |v| {
        let cfg = shape_config(IndexMethod::Identity);
        scalar_on_shape(&curves(0.25), &response_with(v), &grid(M), &cfg)
    });
    assert_rejects("scalar_on_shape polynomial", |v| {
        let cfg = shape_config(IndexMethod::Polynomial(2));
        scalar_on_shape(&curves(v), &response(), &grid(M), &cfg)
    });
}

/// Two-dimensional curves: dimension 0 from `curves`, dimension 1 its square.
fn karcher_nd() -> KarcherMeanResultNd {
    let x = curves(0.25);
    let row = |v: Vec<f64>| FdMatrix::from_column_major(v, 1, M).unwrap();
    let sets: Vec<FdCurveSet> = (0..N)
        .map(|i| FdCurveSet {
            dims: vec![row(x.row(i)), row(x.row(i).iter().map(|v| v * v).collect())],
        })
        .collect();
    karcher_mean_nd(&sets, &grid(M), 2, 1e-2, 0.0).unwrap()
}

#[test]
fn pca_nd_rejects() {
    assert_rejects("pca_nd", |v| {
        let mut km = karcher_nd();
        km.aligned_data[1][(2, M / 2)] = v;
        pca_nd(&km, &grid(M), 2)
    });
}

fn plane_curve(i: usize, scale: f64) -> FdMatrix {
    let mut b = FdMatrix::zeros(2, M);
    for (j, t) in grid(M).into_iter().enumerate() {
        b[(0, j)] = scale * t;
        b[(1, j)] = scale * (0.1 + 0.08 * i as f64) * (3.0 * t).sin();
    }
    b
}

#[test]
fn curve_shape_pca_rejects() {
    assert_rejects("curve_shape_pca", |v| {
        let curves: Vec<FdMatrix> = (0..5).map(|i| plane_curve(i, 1.0)).collect();
        let set = curves_to_set(&curves)?;
        let mut km = curve_shape_karcher_mean(&set, &CurveShapeConfig::default(), 2, 1e-2)?;
        km.shooting_vectors[(1, 3)] = v;
        curve_shape_pca(&km, 2)
    });
}

/// `optimal_rotation` rejects non-finite curves up front; finite curves can still
/// overflow the cross-covariance.
#[test]
fn optimal_rotation_rejects_overflow() {
    let r = within_deadline("optimal_rotation", || {
        optimal_rotation(&plane_curve(1, 1e200), &plane_curve(2, 1e200), false)
    });
    assert!(r.is_err());
}

// ─── Regression, clustering, time series, metric spaces ──────────────────────

#[test]
fn peer_reml_rejects_nonfinite_penalty() {
    assert_rejects("peer REML", |v| {
        let mut q = vec![0.0; M * M];
        for i in 0..M {
            q[i * M + i] = 1.0;
        }
        q[5 * M + 5] = v;
        let mut cfg = PeerConfig::default();
        cfg.penalty = PeerPenalty::Decree(q, M);
        cfg.lambda = LambdaChoice::Reml;
        peer(&curves(0.25), &response(), &grid(M), &cfg)
    });
    assert_rejects("peer REML data", |v| {
        let mut cfg = PeerConfig::default();
        cfg.penalty = PeerPenalty::Ridge;
        cfg.lambda = LambdaChoice::Reml;
        peer(&curves(v), &response(), &grid(M), &cfg)
    });
}

#[test]
fn fosr_rejects_nonfinite_predictor() {
    assert_rejects("fosr", |v| {
        let mut z = FdMatrix::zeros(N, 2);
        for i in 0..N {
            z[(i, 0)] = (i as f64).sin();
            z[(i, 1)] = (i as f64 * 1.7).cos();
        }
        z[(3, 1)] = v;
        fosr(&curves(0.25), &z, 0.1)
    });
}

#[test]
fn pda_rejects() {
    assert_rejects("principal_differential_analysis", |v| {
        principal_differential_analysis(&curves(v), &grid(M), 2)
    });
}

#[test]
fn clustering_rejects() {
    assert_rejects("kshape_fd", |v| {
        kshape_fd(&curves(v), &KShapeConfig::new(2))
    });
    assert_rejects("funfem_cluster", |v| {
        funfem_cluster(&curves(v), &grid(M), &FunFemConfig::default())
    });
    assert_rejects("fun_hddc_cluster", |v| {
        gmm::fun_hddc_cluster(&curves(v), &grid(M), &gmm::FunHddcConfig::default())
    });
}

#[test]
fn time_series_operators_reject() {
    assert_rejects("functional_acf", |v| {
        functional_acf(&curves(v), &grid(M), Some(2), 20, 0.95, 1)
    });
    assert_rejects("dpca", |v| dpca(&curves(v), &grid(M), 2, Some(2), Some(2)));
}

#[test]
fn permdisp_median_rejects() {
    assert_rejects("permdisp median", |v| {
        let x = curves(0.25);
        let mut d = FdMatrix::zeros(N, N);
        for i in 0..N {
            for j in 0..N {
                let s: f64 = (0..M).map(|t| (x[(i, t)] - x[(j, t)]).powi(2)).sum();
                d[(i, j)] = s.sqrt();
            }
        }
        d[(4, 2)] = v;
        d[(2, 4)] = v;
        let labels: Vec<usize> = (0..N).map(|i| i % 2).collect();
        permdisp_with(&d, &labels, None, 9, 1, PermdispType::Median)
    });
}

fn spd(v: f64) -> Vec<f64> {
    vec![2.0, v, 0.1, v, 3.0, 0.2, 0.1, 0.2, 1.5]
}

#[test]
fn spd_power_metric_rejects() {
    assert_rejects("SPD distance", |v| {
        SpdMatrixSpace::new(3, SpdMetric::Power(0.5))?.distance(&spd(v), &spd(0.1))
    });
    assert_rejects("SPD mean object", |v| {
        let s = SpdMatrixSpace::new(3, SpdMetric::Power(0.5))?;
        s.weighted_frechet_mean(&[spd(v), spd(0.1)], &[0.5, 0.5])
    });
    assert_rejects("SPD mean weight", |v| {
        let s = SpdMatrixSpace::new(3, SpdMetric::Power(0.5))?;
        s.weighted_frechet_mean(&[spd(0.2), spd(0.1)], &[0.5, v])
    });
}

/// `gfpca_*` reject non-finite observations up front; huge finite ones overflow the
/// EM / covariance moments. Only termination is required here.
#[test]
fn gfpca_terminates_on_overflow() {
    let huge = || {
        let mut d = sparse(0.25);
        for v in &mut d.values {
            *v *= 1e200;
        }
        d
    };
    let r = within_deadline("gfpca_variational", move || {
        let mut cfg = alignment::GfpcaConfig::default();
        cfg.npc = 1;
        alignment::gfpca_variational(&huge(), alignment::ExpFamily::Gaussian, &cfg)
    });
    assert!(r.is_err());
    let r = within_deadline("gfpca_two_step", move || {
        let mut cfg = alignment::GfpcaConfig::default();
        cfg.npc = 1;
        alignment::gfpca_two_step(&huge(), alignment::ExpFamily::Gaussian, &cfg)
    });
    assert!(r.is_err());
}

/// The polyline matcher rejects non-finite vertices; huge finite ones overflow the
/// segment lengths. Only termination is required here.
#[test]
fn polyline_rotation_search_terminates_on_overflow() {
    let curve3 = |i: usize| {
        let mut b = FdMatrix::zeros(3, 6);
        for j in 0..6 {
            let t = j as f64 / 5.0;
            b[(0, j)] = 1e200 * t;
            b[(1, j)] = 1e200 * (i as f64 + 2.0 * t).sin();
            b[(2, j)] = 1e200 * (i as f64 * t).cos();
        }
        b
    };
    let _ = within_deadline("ab_elastic_match_pl_with", move || {
        let mut cfg = AbPlConfig::default();
        cfg.rotation = true;
        cfg.rotation_grid = 4;
        ab_elastic_match_pl_with(&curve3(1), &curve3(2), 1.0, 0.5, &cfg).is_ok()
    });
}

// ─── Basis smoothing ─────────────────────────────────────────────────────────

fn fdpar(lambda: f64, penalty_entry: Option<f64>) -> FdPar {
    let mut penalty_matrix = bspline_penalty_matrix(&grid(M), 8, 4, 2);
    if let Some(v) = penalty_entry {
        penalty_matrix[0] = v;
    }
    FdPar {
        basis_type: BasisType::Bspline { order: 4 },
        nbasis: 8,
        lambda,
        lfd_order: 2,
        penalty_matrix,
    }
}

#[test]
fn smooth_basis_rejects() {
    assert_rejects("smooth_basis lambda", |v| {
        smooth_basis(&curves(0.25), &grid(M), &fdpar(v, None))
    });
    assert_rejects("smooth_basis penalty", |v| {
        smooth_basis(&curves(0.25), &grid(M), &fdpar(0.1, Some(v)))
    });
    assert_rejects("smooth_basis argvals", |v| {
        smooth_basis(&curves(0.25), &bad_grid(v), &fdpar(0.1, None))
    });
}

#[test]
fn basis_nbasis_cv_scores_are_infinite() {
    for bad in BAD {
        for criterion in [BasisCriterion::Cv, BasisCriterion::Gcv] {
            for bad_lambda in [true, false] {
                let r = within_deadline("basis_nbasis_cv", move || {
                    let bt = BasisType::Bspline { order: 4 };
                    let (t, lambda) = if bad_lambda {
                        (grid(M), bad)
                    } else {
                        (bad_grid(bad), 0.1)
                    };
                    basis_nbasis_cv(&curves(0.25), &t, &[6, 8], &bt, criterion, 3, lambda)
                });
                assert!(r.unwrap().scores.iter().all(|&s| s == f64::INFINITY));
            }
        }
    }
}

#[test]
fn unpenalized_basis_fits_reject() {
    assert_rejects("fourier_fit", |v| {
        fourier_fit(&curves(0.25), &bad_grid(v), 5)
    });
    assert_none("pspline_fit lambda", |v| {
        pspline_fit(&curves(0.25), &grid(M), 8, v, 2)
    });
    assert_none("pspline_fit argvals", |v| {
        pspline_fit(&curves(0.25), &bad_grid(v), 8, 0.1, 2)
    });
    assert_none("fdata_to_basis Fourier", |v| {
        basis::fdata_to_basis(&curves(0.25), &bad_grid(v), 5, ProjectionBasisType::Fourier)
    });
    assert_none("fdata_to_basis B-spline", |v| {
        basis::fdata_to_basis(&curves(0.25), &bad_grid(v), 8, ProjectionBasisType::Bspline)
    });
}

#[test]
fn basis_selection_returns_failure_value() {
    for bad in BAD {
        let nb = within_deadline("select_fourier_nbasis_gcv", move || {
            select_fourier_nbasis_gcv(&curves(0.25), &bad_grid(bad), 3, 9)
        });
        assert_eq!(nb, 3);
        let sel = within_deadline("select_basis_auto", move || {
            select_basis_auto(&curves(0.25), &bad_grid(bad), 0, 0, 0, -1.0, false)
        });
        assert!(sel.selections.iter().all(|s| s.score == f64::INFINITY));
    }
}

// ─── Functions without a `Result`: documented failure values ─────────────────

#[test]
fn ssa_returns_failure_value() {
    for bad in BAD {
        let mut y: Vec<f64> = (0..60).map(|i| (i as f64 * 0.5).sin()).collect();
        y[17] = bad;
        let n = y.len();
        let (r, seasonal) = within_deadline("ssa", {
            let y = y.clone();
            move || {
                (
                    ssa(&y, None, None, None, None),
                    ssa_seasonality(&y, None, None),
                )
            }
        });
        assert_eq!(r.n_components, 0);
        assert!(r.singular_values.is_empty() && r.contributions.is_empty());
        assert_eq!(r.seasonal, vec![0.0; n]);
        assert_eq!(seasonal, (false, 0.0, 0.0));
        let r = within_deadline("ssa_fdata", move || ssa_fdata(&curves(bad), None, None));
        assert_eq!(r.n_components, 0);
    }
}

#[test]
fn detrend_polynomial_returns_failure_value() {
    for bad in BAD {
        let r = within_deadline("detrend_polynomial", move || {
            detrend_polynomial(&curves(0.25), &bad_grid(bad), 2)
        });
        assert!(r.coefficients.is_none());
        let _ = within_deadline("auto_detrend", move || {
            auto_detrend(&curves(0.25), &bad_grid(bad))
        });
        assert_eq!(r.trend, FdMatrix::zeros(N, M));
        assert_eq!(r.detrended, curves(0.25));
    }
}

/// A NaN in one curve does not reach the decomposition (it is of the design matrix),
/// so the other curves keep their exact fit.
#[test]
fn detrend_polynomial_keeps_clean_curves() {
    let clean = detrend_polynomial(&curves(0.25), &grid(M), 2);
    let dirty = detrend_polynomial(&curves(f64::NAN), &grid(M), 2);
    for i in (0..N).filter(|&i| i != 2) {
        assert_eq!(clean.trend.row(i), dirty.trend.row(i));
    }
}

#[test]
fn seasonal_decompositions_return_failure_value() {
    type Decompose = fn(&FdMatrix, &[f64], f64, &str, f64, usize) -> DecomposeResult;
    let fns: [(&str, Decompose); 2] = [
        ("decompose_additive", decompose_additive),
        ("decompose_multiplicative", decompose_multiplicative),
    ];
    for (name, f) in fns {
        for bad in BAD {
            for bad_period in [true, false] {
                let r = within_deadline(name, move || {
                    let (t, p) = if bad_period {
                        (grid(M), bad)
                    } else {
                        (bad_grid(bad), 0.5)
                    };
                    f(&curves(0.25), &t, p, "loess", 0.3, 2)
                });
                assert_eq!(r.trend, FdMatrix::zeros(N, M), "{name}");
                assert_eq!(r.seasonal, FdMatrix::zeros(N, M), "{name}");
                assert_eq!(r.remainder, curves(0.25), "{name}");
            }
        }
    }
}

#[cfg(feature = "linalg")]
#[test]
fn ridge_regression_reports_nonfinite_input() {
    for bad in BAD {
        let r = within_deadline("ridge_regression_fit", move || {
            ridge_regression_fit(&curves(bad), &response(), 0.1, true)
        });
        assert!(r.error.is_some(), "x = {bad}");
        let r = within_deadline("ridge_regression_fit y", move || {
            let mut y = response();
            y[1] = bad;
            ridge_regression_fit(&curves(0.25), &y, 0.1, true)
        });
        assert!(r.error.is_some(), "y = {bad}");
        let r = within_deadline("ridge_regression_fit lambda", move || {
            ridge_regression_fit(&curves(0.25), &response(), bad, true)
        });
        assert!(r.error.is_some(), "lambda = {bad}");
    }
}

/// Functions that skip failed refits: without an up-front check a bad curve would
/// silently drop the folds or replicates containing it.
#[test]
fn resampling_functions_reject() {
    use fdars_core::classification::cv::fclassif_cv;
    use fdars_core::clustering_advanced::{kcfc_cluster, KcfcConfig};
    use fdars_core::explain::{explanation_stability, regression_depth, DepthType};
    use fdars_core::explain_generic::{generic_stability, TaskType};
    use fdars_core::fof_regression::fof_cv;
    use fdars_core::scalar_on_function::{fregre_cv, fregre_lm_multi_cv};

    assert_rejects("fregre_cv", |v| {
        fregre_cv(&curves(v), &response(), None, 1, 2, 4)
    });
    assert_rejects("fregre_lm_multi_cv", |v| {
        fregre_lm_multi_cv(&[(&curves(v), &grid(M))], &response(), None, 2, 4, 1)
    });
    assert_rejects("fof_cv", |v| {
        fof_cv(&curves(v), &curves(0.25), &grid(M), &grid(M), 2, 2, 4, 1)
    });
    assert_rejects("fclassif_cv", |v| {
        let labels: Vec<usize> = (0..N).map(|i| i % 2).collect();
        fclassif_cv(&curves(v), &grid(M), &labels, None, "lda", 2, 3, 1)
    });
    assert_rejects("kcfc_cluster", |v| {
        let mut cfg = KcfcConfig::default();
        cfg.k = 2;
        cfg.ncomp = 1;
        kcfc_cluster(&curves(v), &grid(M), &cfg)
    });
    assert_rejects("explanation_stability", |v| {
        explanation_stability(&curves(v), &response(), None, 2, 10, 1)
    });
    assert_rejects("generic_stability", |v| {
        generic_stability(
            &curves(v),
            &response(),
            None,
            2,
            10,
            1,
            TaskType::Regression,
        )
    });
    assert_rejects("regression_depth", |v| {
        let fit = fregre_lm(&curves(0.25), &response(), None, 2).unwrap();
        let depth = DepthType::FraimanMuniz;
        regression_depth(&fit, &curves(v), &response(), None, 10, depth, 1)
    });
}

#[test]
fn logistic_resampling_functions_reject() {
    use fdars_core::explain::{
        explanation_stability_logistic, regression_depth_logistic, DepthType,
    };
    use fdars_core::scalar_on_function::functional_logistic;

    fn labels() -> Vec<f64> {
        (0..N).map(|i| (i % 2) as f64).collect()
    }
    assert_rejects("explanation_stability_logistic", |v| {
        explanation_stability_logistic(&curves(v), &labels(), None, 2, 20, 1)
    });
    assert_rejects("regression_depth_logistic", |v| {
        let fit = functional_logistic(&curves(0.25), &labels(), None, 2, 25, 1e-6).unwrap();
        let depth = DepthType::FraimanMuniz;
        regression_depth_logistic(&fit, &curves(v), &labels(), None, 10, depth, 1)
    });
}
