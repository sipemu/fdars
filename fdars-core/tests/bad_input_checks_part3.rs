//! Bad input must not look like an answer (GH #118, part 3): alignment, warping, landmark, DTW,
//! kernel and point-cloud functions return NaN of the usual shape, and their `try_*` counterparts
//! an error.

use fdars_core::alignment::*;
use fdars_core::autodiff::{directional_derivative, try_directional_derivative, Dual};
use fdars_core::distance::{l2_distance_matrix, try_l2_distance_matrix};
use fdars_core::elastic_changepoint::{elastic_amp_changepoint, elastic_ph_changepoint};
use fdars_core::elastic_regression::elastic_logistic;
use fdars_core::landmark::*;
use fdars_core::matrix::{FdCurveSet, FdMatrix};
use fdars_core::metric::*;
use fdars_core::shapelet::{try_z_normalize_into, z_normalize_into};
use fdars_core::warping::*;
use fdars_core::FdarError;

const NAN: f64 = f64::NAN;
const INF: f64 = f64::INFINITY;
const M: usize = 21;

fn grid(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1) as f64).collect()
}

fn curves(n: usize, m: usize) -> FdMatrix {
    let mut x = FdMatrix::zeros(n, m);
    for (j, t) in grid(m).into_iter().enumerate() {
        for i in 0..n {
            let u = i as f64;
            x[(i, j)] = (6.0 * t + 0.3 * u).sin() + 0.2 * u * t;
        }
    }
    x
}

/// `x` with a NaN in row `i`.
fn with_nan(x: &FdMatrix, i: usize) -> FdMatrix {
    let mut out = x.clone();
    out[(i, 3)] = NAN;
    out
}

fn with(v: &[f64], j: usize, value: f64) -> Vec<f64> {
    let mut out = v.to_vec();
    out[j] = value;
    out
}

fn all_nan(v: &[f64], len: usize, what: &str) {
    assert_eq!(v.len(), len, "{what}: length");
    assert!(v.iter().all(|x| x.is_nan()), "{what}: {v:?}");
}

fn all_nan_matrix(d: &FdMatrix, shape: (usize, usize), what: &str) {
    assert_eq!(d.shape(), shape, "{what}: shape");
    all_nan(d.as_slice(), shape.0 * shape.1, what);
}

/// NaN in all of row `i` and nowhere else.
fn only_row_nan(d: &FdMatrix, i: usize, what: &str) {
    for r in 0..d.nrows() {
        for (j, v) in d.row(r).iter().enumerate() {
            assert_eq!(v.is_nan(), r == i, "{what}: ({r}, {j}) is {v}");
        }
    }
}

/// The distances of curve `i` are NaN, the others finite. The diagonal may be 0.
fn only_curve_nan(d: &FdMatrix, i: usize, what: &str) {
    for r in 0..d.nrows() {
        for c in 0..d.ncols() {
            if r != c {
                let v = d[(r, c)];
                assert_eq!(v.is_nan(), r == i || c == i, "{what}: ({r}, {c}) is {v}");
            }
        }
    }
}

/// The error names the parameter.
fn names<T: std::fmt::Debug>(r: Result<T, FdarError>, name: &str, what: &str) {
    match &r {
        Err(
            FdarError::InvalidDimension { parameter, .. }
            | FdarError::InvalidParameter { parameter, .. },
        ) if parameter.contains(name) => {}
        _ => panic!("{what}: expected an error about {name}, got {r:?}"),
    }
}

/// Curves, grid and invalid grids: too short, decreasing, repeated, NaN.
fn pair() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let x = curves(2, M);
    (x.row(0), x.row(1), grid(M))
}

fn bad_grids(t: &[f64]) -> [Vec<f64>; 4] {
    let reversed = t.iter().rev().copied().collect();
    [
        t[..t.len() - 1].to_vec(),
        reversed,
        with(t, 5, t[4]),
        with(t, 5, NAN),
    ]
}

// ─── Pairs of curves ────────────────────────────────────────────────────────

/// A curve with a NaN had a finite distance: the SRSF is NaN next to the NaN, and the dynamic
/// program skips NaN costs.
#[test]
fn pair_functions_do_not_align_a_curve_with_nan() {
    let (f1, f2, t) = pair();
    let bad = with(&f2, 7, NAN);
    let inf = with(&f2, 7, INF);
    for f2 in [&bad, &inf] {
        for (what, r) in [
            ("banded", elastic_align_pair_banded(&f1, f2, &t, 0.0, 0.2)),
            ("pair", elastic_align_pair(&f1, f2, &t, 0.0)),
            (
                "constrained",
                elastic_align_pair_constrained(&f1, f2, &t, &[(0.5, 0.45)], 0.0).into_pair(),
            ),
        ] {
            assert!(r.distance.is_nan(), "{what}: {}", r.distance);
            all_nan(&r.gamma, M, what);
            all_nan(&r.f_aligned, M, what);
        }
        for (what, d) in [
            ("elastic", elastic_distance(&f1, f2, &t, 0.0)),
            ("banded", elastic_distance_banded(&f1, f2, &t, 0.0, 0.2)),
            ("amplitude", amplitude_distance(&f1, f2, &t, 0.0)),
            ("phase", phase_distance_pair(&f1, f2, &t, 0.0)),
        ] {
            assert!(d.is_nan(), "{what}: {d}");
        }
        let d = elastic_decomposition(&f1, f2, &t, 0.0);
        assert!(d.d_amplitude.is_nan() && d.d_phase.is_nan());
        names(try_elastic_distance(&f1, f2, &t, 0.0), "f2", "elastic");
        names(
            try_elastic_distance_banded(&f1, f2, &t, 0.0, 0.2),
            "f2",
            "banded",
        );
        names(try_amplitude_distance(&f1, f2, &t, 0.0), "f2", "amplitude");
        names(try_phase_distance_pair(&f1, f2, &t, 0.0), "f2", "phase");
        names(try_elastic_decomposition(&f1, f2, &t, 0.0), "f2", "decomp");
        names(
            try_elastic_align_pair_banded(&f1, f2, &t, 0.0, 0.2),
            "f2",
            "align banded",
        );
    }
}

trait IntoPair {
    fn into_pair(self) -> AlignmentResult;
}

impl IntoPair for ConstrainedAlignmentResult {
    fn into_pair(self) -> AlignmentResult {
        let (f1, f2, t) = pair();
        let mut r = elastic_align_pair(&f1, &f2, &t, 0.0);
        r.gamma = self.gamma;
        r.f_aligned = self.f_aligned;
        r.distance = self.distance;
        r
    }
}

#[test]
fn pair_functions_reject_bad_grids_and_weights() {
    let (f1, f2, t) = pair();
    for g in &bad_grids(&t) {
        for (what, d) in [
            ("elastic", elastic_distance(&f1, &f2, g, 0.0)),
            ("banded", elastic_distance_banded(&f1, &f2, g, 0.0, 0.2)),
            ("amplitude", amplitude_distance(&f1, &f2, g, 0.0)),
            ("phase", phase_distance_pair(&f1, &f2, g, 0.0)),
        ] {
            assert!(d.is_nan(), "{what}: {d}");
        }
        assert!(try_elastic_distance(&f1, &f2, g, 0.0).is_err());
        assert!(try_phase_distance_pair(&f1, &f2, g, 0.0).is_err());
        assert!(try_elastic_decomposition(&f1, &f2, g, 0.0).is_err());
    }
    for lambda in [-1.0, NAN] {
        assert!(elastic_distance(&f1, &f2, &t, lambda).is_nan());
        assert!(phase_distance_pair(&f1, &f2, &t, lambda).is_nan());
        names(
            try_elastic_distance(&f1, &f2, &t, lambda),
            "lambda",
            "lambda",
        );
    }
    assert!(elastic_distance_banded(&f1, &f2, &t, 0.0, NAN).is_nan());
    names(
        try_elastic_distance_banded(&f1, &f2, &t, 0.0, NAN),
        "band_frac",
        "band",
    );

    // Valid input: the same numbers.
    let d = elastic_distance(&f1, &f2, &t, 0.1);
    assert!(d.is_finite());
    assert_eq!(try_elastic_distance(&f1, &f2, &t, 0.1).unwrap(), d);
    assert_eq!(
        try_elastic_align_pair_banded(&f1, &f2, &t, 0.1, 0.2).unwrap(),
        elastic_align_pair_banded(&f1, &f2, &t, 0.1, 0.2)
    );
    assert_eq!(
        try_elastic_decomposition(&f1, &f2, &t, 0.1).unwrap(),
        elastic_decomposition(&f1, &f2, &t, 0.1)
    );
}

// ─── Distance matrices ──────────────────────────────────────────────────────

#[test]
fn distance_matrices_mark_only_the_curve_with_nan() {
    let t = grid(M);
    let x = curves(4, M);
    let bad = with_nan(&x, 2);
    for (what, d) in [
        ("self", elastic_self_distance_matrix(&bad, &t, 0.0)),
        (
            "self banded",
            elastic_self_distance_matrix_banded(&bad, &t, 0.0, 0.2),
        ),
        ("amplitude", amplitude_self_distance_matrix(&bad, &t, 0.0)),
        ("phase", phase_self_distance_matrix(&bad, &t, 0.0)),
        ("l2", l2_distance_matrix(&bad, &t)),
    ] {
        assert_eq!(d.shape(), (4, 4), "{what}");
        only_curve_nan(&d, 2, what);
    }
    let y = curves(3, M);
    only_row_nan(
        &elastic_cross_distance_matrix(&bad, &y, &t, 0.0),
        2,
        "cross",
    );
    only_row_nan(
        &elastic_cross_distance_matrix_banded(&bad, &y, &t, 0.0, 0.2),
        2,
        "cross banded",
    );
    names(
        try_elastic_self_distance_matrix(&bad, &t, 0.0),
        "data",
        "self",
    );
    names(
        try_elastic_self_distance_matrix_banded(&bad, &t, 0.0, 0.2),
        "data",
        "self banded",
    );
    names(
        try_elastic_cross_distance_matrix(&bad, &y, &t, 0.0),
        "data1",
        "cross",
    );
    names(
        try_elastic_cross_distance_matrix_banded(&y, &bad, &t, 0.0, 0.2),
        "data2",
        "cross banded",
    );
    names(
        try_amplitude_self_distance_matrix(&bad, &t, 0.0),
        "data",
        "amplitude",
    );
    names(
        try_phase_self_distance_matrix(&bad, &t, 0.0),
        "data",
        "phase",
    );
    names(try_l2_distance_matrix(&bad, &t), "data", "l2");
}

#[test]
fn distance_matrices_reject_bad_grids() {
    let t = grid(M);
    let x = curves(3, M);
    for g in &bad_grids(&t) {
        for (what, d) in [
            ("self", elastic_self_distance_matrix(&x, g, 0.0)),
            ("cross", elastic_cross_distance_matrix(&x, &x, g, 0.0)),
            ("phase", phase_self_distance_matrix(&x, g, 0.0)),
        ] {
            all_nan_matrix(&d, (3, 3), what);
        }
        assert!(try_elastic_self_distance_matrix(&x, g, 0.0).is_err());
        assert!(try_elastic_cross_distance_matrix(&x, &x, g, 0.0).is_err());
        assert!(try_phase_self_distance_matrix(&x, g, 0.0).is_err());
    }
    all_nan_matrix(&l2_distance_matrix(&x, &t[..M - 1]), (3, 3), "l2");
    names(try_l2_distance_matrix(&x, &t[..M - 1]), "argvals", "l2");
    // Sets on different numbers of points.
    let short = curves(2, M - 1);
    all_nan_matrix(
        &elastic_cross_distance_matrix(&x, &short, &t, 0.0),
        (3, 2),
        "cross",
    );
    names(
        try_elastic_cross_distance_matrix(&x, &short, &t, 0.0),
        "data2",
        "cross",
    );
    assert_eq!(
        try_elastic_self_distance_matrix(&x, &t, 0.0).unwrap(),
        elastic_self_distance_matrix(&x, &t, 0.0)
    );
}

// ─── Sets of curves ─────────────────────────────────────────────────────────

/// One NaN curve gave a finite mean and finite warps for all curves; `max_iter = 0` a wrong mean.
#[test]
fn karcher_mean_of_data_with_nan_is_nan() {
    let t = grid(M);
    let x = curves(4, M);
    let bad = with_nan(&x, 1);
    for (what, r) in [
        ("nan", karcher_mean(&bad, &t, 5, 1e-3, 0.0)),
        ("banded", karcher_mean_banded(&bad, &t, 5, 1e-3, 0.0, 0.2)),
        ("grid", karcher_mean(&x, &t[..M - 1], 5, 1e-3, 0.0)),
        ("lambda", karcher_mean(&x, &t, 5, 1e-3, -1.0)),
        ("max_iter", karcher_mean(&x, &t, 0, 1e-3, 0.0)),
        ("tol", karcher_mean(&x, &t, 5, NAN, 0.0)),
    ] {
        all_nan(&r.mean, M, what);
        all_nan(&r.mean_srsf, M, what);
        all_nan_matrix(&r.gammas, (4, M), what);
        all_nan_matrix(&r.aligned_data, (4, M), what);
        assert!(!r.converged, "{what}");
    }
    names(try_karcher_mean(&bad, &t, 5, 1e-3, 0.0), "data", "nan");
    names(
        try_karcher_mean(&x, &t[..M - 1], 5, 1e-3, 0.0),
        "argvals",
        "grid",
    );
    names(try_karcher_mean(&x, &t, 5, 1e-3, -1.0), "lambda", "lambda");
    names(try_karcher_mean(&x, &t, 0, 1e-3, 0.0), "max_iter", "iter");
    names(try_karcher_mean(&x, &t, 5, NAN, 0.0), "tol", "tol");
    names(
        try_karcher_mean_banded(&bad, &t, 5, 1e-3, 0.0, 0.2),
        "data",
        "banded",
    );
    assert_eq!(
        try_karcher_mean(&x, &t, 5, 1e-3, 0.0).unwrap(),
        karcher_mean(&x, &t, 5, 1e-3, 0.0)
    );
}

#[test]
fn align_to_target_marks_only_the_curve_with_nan() {
    let t = grid(M);
    let x = curves(3, M);
    let target = x.row(0);
    let bad = with_nan(&x, 1);
    let r = align_to_target(&bad, &target, &t, 0.0);
    only_row_nan(&r.gammas, 1, "gammas");
    only_row_nan(&r.aligned_data, 1, "aligned");
    assert!(r.distances[1].is_nan() && r.distances[2].is_finite());
    names(try_align_to_target(&bad, &target, &t, 0.0), "data", "nan");

    for (tgt, g) in [
        (with(&target, 3, NAN), t.clone()),
        (target[..M - 1].to_vec(), t.clone()),
        (target.clone(), t[..M - 1].to_vec()),
    ] {
        let r = align_to_target(&x, &tgt, &g, 0.0);
        all_nan_matrix(&r.gammas, (3, M), "gammas");
        all_nan(&r.distances, 3, "distances");
        assert!(try_align_to_target(&x, &tgt, &g, 0.0).is_err());
    }
    assert_eq!(
        try_align_to_target(&x, &target, &t, 0.0).unwrap(),
        align_to_target(&x, &target, &t, 0.0)
    );
}

#[test]
fn quality_and_diagnostics_reject_inputs_that_do_not_match() {
    let t = grid(M);
    let x = curves(4, M);
    let k = karcher_mean(&x, &t, 5, 1e-3, 0.0);
    let other = curves(3, M);
    for (what, q) in [
        ("curves", alignment_quality(&other, &k, &t)),
        ("nan", alignment_quality(&with_nan(&x, 0), &k, &t)),
        ("grid", alignment_quality(&x, &k, &t[..M - 1])),
    ] {
        assert!(q.total_variance.is_nan(), "{what}");
        assert!(q.mean_warp_complexity.is_nan(), "{what}");
    }
    names(try_alignment_quality(&other, &k, &t), "karcher", "curves");
    names(
        try_alignment_quality(&with_nan(&x, 0), &k, &t),
        "data",
        "nan",
    );
    assert_eq!(
        try_alignment_quality(&x, &k, &t).unwrap(),
        alignment_quality(&x, &k, &t)
    );

    let bad = with_nan(&x, 0);
    assert!(pairwise_consistency(&bad, &t, 0.0, 10).is_nan());
    names(
        try_pairwise_consistency(&bad, &t, 0.0, 10),
        "data",
        "consistency",
    );
    // Fewer than 3 curves: 0 is kept, the `try_*` version tells.
    let two = curves(2, M);
    assert_eq!(pairwise_consistency(&two, &t, 0.0, 10), 0.0);
    names(try_pairwise_consistency(&two, &t, 0.0, 10), "data", "two");

    // A pair that cannot be diagnosed is flagged.
    let cfg = DiagnosticConfig::default();
    let (f1, f2) = (x.row(0), x.row(1));
    let pair = elastic_align_pair(&f1, &f2, &t, 0.0);
    let d = diagnose_pairwise(&f1, &with(&f2, 2, NAN), &pair, &t, &cfg);
    assert!(d.flagged && d.warp_complexity.is_nan() && !d.issues.is_empty());
    names(
        try_diagnose_pairwise(&f1, &with(&f2, 2, NAN), &pair, &t, &cfg),
        "f2",
        "diagnose",
    );
}

#[test]
fn tsrvf_rejects_bad_input() {
    let t = grid(M);
    let x = curves(4, M);
    let bad = with_nan(&x, 2);
    let r = tsrvf_transform(&bad, &t, 5, 1e-3, 0.0);
    all_nan_matrix(&r.tangent_vectors, (4, M), "tangent vectors");
    assert!(!r.converged);
    names(try_tsrvf_transform(&bad, &t, 5, 1e-3, 0.0), "data", "nan");
    for method in [
        TransportMethod::LogMap,
        TransportMethod::SchildsLadder,
        TransportMethod::PoleLadder,
    ] {
        let r = tsrvf_transform_with_method(&bad, &t, 5, 1e-3, 0.0, method);
        all_nan_matrix(&r.tangent_vectors, (4, M), "tangent vectors");
        names(
            try_tsrvf_transform_with_method(&bad, &t, 5, 1e-3, 0.0, method),
            "data",
            "nan",
        );
    }
    let k = karcher_mean(&x, &t, 5, 1e-3, 0.0);
    let r = tsrvf_from_alignment(&k, &t[..M - 1]);
    all_nan_matrix(&r.tangent_vectors, (4, M), "grid");
    names(try_tsrvf_from_alignment(&k, &t[..M - 1]), "argvals", "grid");
    let ok = try_tsrvf_from_alignment(&k, &t).unwrap();
    assert_eq!(ok, tsrvf_from_alignment(&k, &t));
    all_nan_matrix(&tsrvf_inverse(&ok, &t[..M - 1]), (4, M), "inverse");
    names(try_tsrvf_inverse(&ok, &t[..M - 1]), "argvals", "inverse");
    assert_eq!(try_tsrvf_inverse(&ok, &t).unwrap(), tsrvf_inverse(&ok, &t));
}

// ─── SRSF, warps, sphere ────────────────────────────────────────────────────

#[test]
fn srsf_and_warp_functions_reject_bad_input() {
    let (f, _, t) = pair();
    let x = curves(2, M);
    for g in &bad_grids(&t) {
        all_nan_matrix(&srsf_transform(&x, g), (2, M), "srsf");
        all_nan(&srsf_inverse(&f, g, 0.0), M, "inverse");
        all_nan(&reparameterize_curve(&f, g, &t), M, "reparameterize");
        all_nan(&compose_warps(&t, &t, g), M, "compose");
        assert!(warp_inverse_error(&t, &t, g).is_nan());
        assert!(warp_complexity(&t, g).is_nan());
        assert!(warp_smoothness(&t, g).is_nan());
        all_nan(&invert_gamma(&t, g), g.len(), "invert");
        assert!(phase_distance(&t, g).is_nan());
        assert!(try_srsf_transform(&x, g).is_err());
        assert!(try_srsf_inverse(&f, g, 0.0).is_err());
        assert!(try_reparameterize_curve(&f, g, &t).is_err());
        assert!(try_compose_warps(&t, &t, g).is_err());
        assert!(try_warp_inverse_error(&t, &t, g).is_err());
        assert!(try_warp_complexity(&t, g).is_err());
        assert!(try_warp_smoothness(&t, g).is_err());
        assert!(try_invert_gamma(&t, g).is_err());
        assert!(try_phase_distance(&t, g).is_err());
    }
    names(
        try_compose_warps(&with(&t, 2, NAN), &t, &t),
        "gamma1",
        "compose",
    );
    assert!(warp_smoothness(&with(&t, 2, NAN), &t).is_nan());
    assert!(phase_distance(&with(&t, 2, NAN), &t).is_nan());
    // Valid: two points make a linear warp.
    assert_eq!(try_warp_smoothness(&[0.0, 1.0], &[0.0, 1.0]).unwrap(), 0.0);

    // A warp is not a warp if it is constant or decreases.
    for g in [vec![0.5; M], t.iter().rev().copied().collect()] {
        all_nan(&invert_gamma(&g, &t), M, "invert");
        names(try_invert_gamma(&g, &t), "gam", "invert");
        let mut h = g.clone();
        normalize_warp(&mut h, &t);
        assert_eq!(
            h.iter().all(|v| v.is_nan()),
            try_normalize_warp(&mut g.clone(), &t).is_err()
        );
    }
    let mut g = with(&t, 4, NAN);
    normalize_warp(&mut g, &t);
    all_nan(&g, M, "normalize");
    let before = with(&t, 4, NAN);
    let mut g = before.clone();
    names(try_normalize_warp(&mut g, &t), "gam", "normalize");
    assert_eq!(g[5], before[5], "unchanged on an error");
}

#[test]
fn sphere_functions_reject_bad_input() {
    let t = grid(M);
    let one = vec![1.0; M];
    let bad = with(&one, 3, NAN);
    let short = &one[..M - 1];
    let h = t[1];
    // The derivative at a point does not use the value there.
    let psi = gam_to_psi(&with(&t, 3, NAN), h);
    assert!(psi[2].is_nan() && psi[4].is_nan());
    all_nan(&gam_to_psi(&t, 0.0), M, "gam_to_psi step");
    all_nan(
        &gam_to_psi_smooth(&with(&t, 3, NAN), h),
        M,
        "gam_to_psi_smooth",
    );
    all_nan(&psi_to_gam(&bad, &t), M, "psi_to_gam");
    all_nan(&psi_to_gam(&[0.0; M], &t), M, "psi_to_gam zero");
    assert!(inner_product_l2(&one, short, &t).is_nan());
    assert!(l2_norm_l2(short, &t).is_nan());
    all_nan(&inv_exp_map_sphere(&one, &bad, &t), M, "log");
    all_nan(&exp_map_sphere(&one, short, &t), M, "exp");

    names(try_gam_to_psi(&with(&t, 3, NAN), h), "gam", "gam_to_psi");
    names(try_gam_to_psi(&t, 0.0), "h", "gam_to_psi step");
    names(
        try_gam_to_psi_smooth(&with(&t, 3, NAN), h),
        "gam",
        "gam_to_psi_smooth",
    );
    names(try_psi_to_gam(&bad, &t), "psi", "psi_to_gam");
    names(try_inner_product_l2(&one, short, &t), "psi2", "inner");
    assert!(try_l2_norm_l2(short, &t).is_err());
    assert!(try_inv_exp_map_sphere(&one, &bad, &t).is_err());
    assert!(try_exp_map_sphere(&one, short, &t).is_err());
    assert_eq!(try_l2_norm_l2(&one, &t).unwrap(), l2_norm_l2(&one, &t));
}

#[test]
fn rbfgs_lambda_factor_rejects_bad_srsfs() {
    let cfg = WarpOptimConfig::default();
    let q = vec![1.0; 5];
    assert!(cfg.rbfgs_lambda_factor(&q, &q[..4]).is_nan());
    names(cfg.try_rbfgs_lambda_factor(&q, &q[..4]), "q2", "factor");
    names(
        cfg.try_rbfgs_lambda_factor(&with(&q, 1, NAN), &q),
        "q1",
        "factor",
    );
}

// ─── Curves in R^d, gradients ───────────────────────────────────────────────

#[test]
fn nd_functions_reject_bad_input() {
    let t = grid(M);
    let x = curves(2, M);
    let set = |dims: Vec<FdMatrix>| FdCurveSet { dims };
    let ok = set(vec![x.clone(), x.clone()]);
    let bad = set(vec![x.clone(), with_nan(&x, 0)]);
    let line = set(vec![x.clone()]);
    for (what, other) in [("nan", &bad), ("dims", &line)] {
        let r = elastic_align_pair_nd(&ok, other, &t, 0.0);
        all_nan(&r.gamma, M, what);
        assert_eq!(r.f_aligned.len(), other.ndim(), "{what}");
        assert!(r.distance.is_nan(), "{what}");
        assert!(elastic_distance_nd(&ok, other, &t, 0.0).is_nan(), "{what}");
        names(try_elastic_align_pair_nd(&ok, other, &t, 0.0), "f2", what);
        assert!(try_elastic_distance_nd(&ok, other, &t, 0.0).is_err());
    }
    let q = srsf_transform_nd(&ok, &t[..M - 1]);
    all_nan_matrix(&q.dims[1], (2, M), "srsf");
    names(try_srsf_transform_nd(&bad, &t), "data", "srsf");
    // A NaN at one point: the norm is NaN, so every dimension is.
    let q = srsf_transform_nd(&bad, &t);
    assert!(q.dims[0][(0, 3)].is_nan() || q.dims[0][(0, 2)].is_nan());

    let q = vec![vec![1.0; M], vec![0.5; M]];
    let r = srsf_inverse_nd(&q, &t, &[0.0]);
    all_nan(&r[0], M, "inverse");
    names(try_srsf_inverse_nd(&q, &t, &[0.0]), "f0", "inverse");
    let ragged = vec![vec![1.0; M], vec![0.5; M - 1]];
    assert!(srsf_inverse_nd(&ragged, &t, &[0.0, 0.0])[0][0].is_nan());
    names(try_srsf_inverse_nd(&ragged, &t, &[0.0, 0.0]), "q", "ragged");
}

#[test]
fn differentiable_functions_give_a_nan_gradient() {
    let (f, _, t) = pair();
    let dual: Vec<Dual> = f.iter().map(|&v| Dual::seed(v)).collect();
    let w = vec![1.0 / M as f64; M];
    let d = amplitude_distance_at_warp_generic(&f, &dual, &t[..M - 1], &t, &w);
    assert!(d.value.is_nan() && d.tangent.is_nan());
    names(
        try_amplitude_distance_at_warp_generic(&f, &dual, &t[..M - 1], &t, &w),
        "warping",
        "amplitude",
    );

    let s = soft_dtw_distance_generic(&dual, &dual[..5], 0.0);
    assert!(s.value.is_nan() && s.tangent.is_nan());
    names(
        try_soft_dtw_distance_generic(&dual, &dual[..5], 0.0),
        "gamma",
        "soft-DTW",
    );
    // An empty series, too.
    let s: Dual = soft_dtw_distance_generic(&dual, &[], 1.0);
    assert!(s.value.is_nan());

    let sq = |x: &[Dual]| x[0] * x[0];
    let (v, g) = directional_derivative(sq, &[2.0], &[1.0, 0.0]);
    assert!(v.is_nan() && g.is_nan());
    names(
        try_directional_derivative(sq, &[2.0], &[1.0, 0.0]),
        "direction",
        "derivative",
    );
    assert_eq!(
        try_directional_derivative(sq, &[2.0], &[1.0]).unwrap(),
        (4.0, 4.0)
    );
}

// ─── DTW family, kernels, point clouds ──────────────────────────────────────

/// A NaN or an empty series gave `inf` for DTW, an empty series 0 for soft-DTW and `gak`.
#[test]
fn dtw_family_rejects_bad_input_but_not_unequal_lengths() {
    let (x, y) = ([0.0, 1.0, 2.0, 1.0], [0.0, 2.0, 1.0]);
    let bad = [0.0, NAN, 1.0];
    type F = fn(&[f64], &[f64]) -> f64;
    type T = fn(&[f64], &[f64]) -> Result<f64, FdarError>;
    let cases: [(&str, F, T); 4] = [
        (
            "dtw",
            |a, b| dtw_distance(a, b, 2.0, 10),
            |a, b| try_dtw_distance(a, b, 2.0, 10),
        ),
        (
            "soft",
            |a, b| soft_dtw_distance(a, b, 1.0),
            |a, b| try_soft_dtw_distance(a, b, 1.0),
        ),
        (
            "divergence",
            |a, b| soft_dtw_divergence(a, b, 1.0),
            |a, b| try_soft_dtw_divergence(a, b, 1.0),
        ),
        ("gak", |a, b| gak(a, b, 1.0), |a, b| try_gak(a, b, 1.0)),
    ];
    for (what, f, try_f) in cases {
        assert!(f(&x, &y).is_finite(), "{what}: unequal lengths");
        assert_eq!(try_f(&x, &y).unwrap(), f(&x, &y), "{what}");
        assert!(f(&x, &bad).is_nan(), "{what}: NaN");
        assert!(f(&bad, &y).is_nan(), "{what}: NaN first");
        assert!(f(&x, &[]).is_nan(), "{what}: empty");
        names(try_f(&x, &bad), "y", what);
        assert!(try_f(&x, &[]).is_err(), "{what}: empty");
    }
    for p in [0.0, -1.0, NAN] {
        assert!(dtw_distance(&x, &y, p, 10).is_nan());
        names(try_dtw_distance(&x, &y, p, 10), "p", "dtw p");
        assert!(soft_dtw_distance(&x, &y, p).is_nan());
        names(try_soft_dtw_distance(&x, &y, p), "gamma", "gamma");
        assert!(gak(&x, &y, p).is_nan());
        names(try_gak(&x, &y, p), "sigma", "sigma");
    }
    // Documented: no admissible path is an infinite distance, not an error.
    assert_eq!(dtw_distance(&x, &y, 2.0, 0), INF);
    assert_eq!(try_dtw_distance(&x, &y, 2.0, 0).unwrap(), INF);
    // Any large window means no window.
    assert_eq!(
        dtw_distance(&x, &y, 2.0, usize::MAX),
        dtw_distance(&x, &y, 2.0, 7)
    );
    // These return `Result` and gave `Ok(inf)` or `Ok(NaN)`.
    names(
        dtw_distance_windowed(&x, &bad, 2.0, DtwWindow::None),
        "y",
        "windowed",
    );
    names(gak_triangular(&x, &bad, 1.0, 2), "y", "triangular");
}

#[test]
fn bandwidth_and_barycenter_reject_bad_input() {
    let x = curves(4, M);
    let bad = with_nan(&x, 1);
    assert!(sigma_gak(&bad).is_nan());
    names(try_sigma_gak(&bad), "data", "sigma");
    assert!(sigma_gak(&curves(1, M)).is_nan());
    names(try_sigma_gak(&curves(1, M)), "data", "one curve");
    assert_eq!(try_sigma_gak(&x).unwrap(), sigma_gak(&x));
    // The Gram matrix of one curve needs no bandwidth.
    let g = gak_gram_matrix(&curves(1, M), &GakConfig::default()).unwrap();
    assert_eq!(g[(0, 0)], 1.0);
    names(
        gak_gram_matrix(&bad, &GakConfig::with_sigma(1.0)),
        "data",
        "gram",
    );

    for (what, r) in [
        ("nan", soft_dtw_barycenter(&bad, 1.0, 5, 1e-6)),
        ("gamma", soft_dtw_barycenter(&x, 0.0, 5, 1e-6)),
        ("tol", soft_dtw_barycenter(&x, 1.0, 5, NAN)),
        (
            "empty",
            soft_dtw_barycenter(&FdMatrix::zeros(0, M), 1.0, 5, 1e-6),
        ),
    ] {
        all_nan(&r.barycenter, M, what);
        assert!(!r.converged && r.n_iter == 0, "{what}");
    }
    names(try_soft_dtw_barycenter(&bad, 1.0, 5, 1e-6), "data", "nan");
    names(try_soft_dtw_barycenter(&x, 0.0, 5, 1e-6), "gamma", "gamma");
    let mut cfg = SoftDtwBarycenterConfig::default();
    cfg.gamma = -1.0;
    assert!(soft_dtw_barycenter_with_config(&x, &cfg).barycenter[0].is_nan());
    names(
        try_soft_dtw_barycenter_with_config(&x, &cfg),
        "gamma",
        "config",
    );
}

/// The distance to an empty cloud or one with a NaN was infinite.
#[test]
fn hausdorff_3d_rejects_empty_and_nan_clouds() {
    let a = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)];
    let b = [(0.0, 0.0, 2.0)];
    assert_eq!(
        try_hausdorff_3d(&a, &b).unwrap(),
        hausdorff_3d(&a, &b),
        "clouds of different sizes are valid"
    );
    assert!(hausdorff_3d(&a, &b).is_finite());
    for bad in [&[][..], &[(0.0, NAN, 0.0)][..]] {
        assert!(hausdorff_3d(&a, bad).is_nan());
        assert!(hausdorff_3d(bad, &a).is_nan());
        names(try_hausdorff_3d(&a, bad), "points2", "cloud");
    }
}

// ─── Landmarks, normalization ───────────────────────────────────────────────

#[test]
fn landmark_registration_does_not_return_curves_on_a_wrong_grid() {
    let t = grid(M);
    let x = curves(2, M);
    let marks = vec![vec![0.3], vec![0.25]];
    let r = landmark_register(&x, &t[..M - 1], &marks, None);
    all_nan_matrix(&r.registered, (2, M), "grid length");
    let r = detect_and_register(&x, &t[..M - 1], LandmarkKind::Peak, 0.1, 1);
    all_nan_matrix(&r.registered, (2, M), "detect: grid length");

    for g in &bad_grids(&t)[1..] {
        let r = landmark_register(&x, g, &marks, None);
        all_nan_matrix(&r.registered, (2, M), "grid");
        all_nan_matrix(&r.gammas, (2, M), "grid: warps");
        let r = detect_and_register(&x, g, LandmarkKind::Peak, 0.1, 1);
        all_nan_matrix(&r.registered, (2, M), "detect: grid");
    }
    let unordered = vec![vec![0.6, 0.3], vec![0.25, 0.5]];
    let r = landmark_register(&x, &t, &unordered, None);
    all_nan_matrix(&r.registered, (2, M), "unordered landmarks");
    let r = detect_and_register(&with_nan(&x, 0), &t, LandmarkKind::Peak, 0.1, 1);
    all_nan_matrix(&r.registered, (2, M), "detect: nan");
    names(
        try_detect_and_register(&with_nan(&x, 0), &t, LandmarkKind::Peak, 0.1, 1),
        "data",
        "detect",
    );
    assert_eq!(
        try_landmark_register(&x, &t, &marks, None).unwrap(),
        landmark_register(&x, &t, &marks, None)
    );
}

#[test]
fn detect_landmarks_tells_no_landmarks_from_bad_input() {
    let (f, _, t) = pair();
    let kind = LandmarkKind::Peak;
    assert_eq!(
        try_detect_landmarks(&f, &t, kind, 0.1).unwrap(),
        detect_landmarks(&f, &t, kind, 0.1)
    );
    assert!(!detect_landmarks(&f, &t, kind, 0.1).is_empty());
    let bad = with(&f, 3, NAN);
    assert!(detect_landmarks(&bad, &t, kind, 0.1).is_empty());
    names(try_detect_landmarks(&bad, &t, kind, 0.1), "curve", "nan");
    names(
        try_detect_landmarks(&f, &t, kind, NAN),
        "min_prominence",
        "p",
    );
    for g in &bad_grids(&t) {
        names(try_detect_landmarks(&f, g, kind, 0.1), "argvals", "grid");
    }
    names(
        try_detect_landmarks(&f, &t, LandmarkKind::Custom, 0.1),
        "kind",
        "custom",
    );
}

#[test]
fn z_normalize_into_fills_nan_when_lengths_differ() {
    let mut out = [0.0; 3];
    z_normalize_into(&[1.0, 2.0], &mut out);
    all_nan(&out, 3, "lengths");
    let mut out = [7.0; 3];
    names(try_z_normalize_into(&[1.0, 2.0], &mut out), "dst", "dst");
    names(
        try_z_normalize_into(&[1.0, NAN, 2.0], &mut out),
        "src",
        "src",
    );
    assert_eq!(out, [7.0; 3], "unchanged on an error");
    try_z_normalize_into(&[1.0, 2.0, 3.0], &mut out).unwrap();
    assert_eq!(out[1], 0.0);
}

// ─── Functions that return `Result`: no `Ok` for a curve with a NaN ─────────

#[test]
fn elastic_functions_with_result_reject_nan_data() {
    let t = grid(M);
    let x = curves(6, M);
    let bad = with_nan(&x, 1);
    let (f1, f2) = (x.row(0), bad.row(1));
    let data = |r: Result<(), FdarError>, what: &str| names(r, "data", what);
    let second = |r: Result<(), FdarError>, what: &str| names(r, "f2", what);
    let robust = RobustKarcherConfig::default();
    let warp = WarpOptimConfig::default();

    data(karcher_median(&bad, &t, &robust).map(drop), "median");
    data(robust_karcher_mean(&bad, &t, &robust).map(drop), "robust");
    data(
        karcher_mean_with_config(&bad, &t, 3, 1e-3, &warp).map(drop),
        "config",
    );
    data(
        elastic_self_distance_matrix_with_config(&bad, &t, &warp).map(drop),
        "matrix",
    );
    data(
        align_to_target_with_config(&bad, &f1, &t, &warp).map(drop),
        "target",
    );
    data(
        elastic_boxplots(&bad, &t, 0.0, &ElasticBoxplotConfig::default()).map(drop),
        "boxplots",
    );
    data(elastic_depth(&bad, &t, 0.0).map(drop), "depth");
    data(
        elastic_outlier_detection(&bad, &t, &ElasticOutlierConfig::default()).map(drop),
        "outliers",
    );
    data(
        lambda_cv(&bad, &t, &LambdaCvConfig::default()).map(drop),
        "lambda_cv",
    );
    data(
        peak_persistence(&bad, &t, &[0.0, 0.1], 3, 1e-3).map(drop),
        "persistence",
    );
    data(
        transfer_alignment(&bad, &x, &t, &TransferAlignConfig::default()).map(drop),
        "transfer",
    );
    data(
        elastic_dpmeans(&bad, &t, &DpMeansConfig::default()).map(drop),
        "dpmeans",
    );
    let q = ShapeQuotient::Reparameterization;
    data(
        shape_mean(&bad, &t, q, 0.0, 3, 1e-3).map(drop),
        "shape mean",
    );
    data(
        shape_self_distance_matrix(&bad, &t, q, 0.0).map(drop),
        "shape matrix",
    );
    data(
        srsf_presmooth(&bad, &t, &SrsfSmoothing::default()).map(drop),
        "presmooth",
    );
    data(
        amplitude_phase_decomposition(&bad, &x, &t).map(drop),
        "decomposition",
    );
    data(
        elastic_amp_changepoint(&bad, &t, 0.0, 3, 20, 1).map(drop),
        "amplitude changepoint",
    );
    data(
        elastic_ph_changepoint(&bad, &t, 0.0, 3, 20, 1).map(drop),
        "phase changepoint",
    );
    data(
        elastic_logistic(&bad, &[1, -1, 1, 1, -1, -1], &t, 3, 0.1, 3, 1e-3).map(drop),
        "logistic",
    );

    second(
        elastic_align_pair_with_config(&f1, &f2, &t, &warp).map(drop),
        "pair",
    );
    second(curve_geodesic(&f1, &f2, &t, 3, 0.0).map(drop), "geodesic");
    second(
        elastic_align_pair_multires(&f1, &f2, &t, &MultiresConfig::default()).map(drop),
        "multires",
    );
    second(
        elastic_align_pair_closed(&f1, &f2, &t, 0.0).map(drop),
        "closed",
    );
    second(
        bayesian_align_pair(&f1, &f2, &t, &BayesianAlignConfig::default()).map(drop),
        "bayesian",
    );
    names(
        elastic_partial_match(&f1, &f2, &t, &t, &PartialMatchConfig::default()),
        "target",
        "partial match",
    );

    let mut gammas = FdMatrix::zeros(4, M);
    for (j, &v) in t.iter().enumerate() {
        for i in 0..4 {
            gammas[(i, j)] = v;
        }
    }
    let bad = with_nan(&gammas, 0);
    names(warp_statistics(&bad, &t, 0.9), "gammas", "statistics");
    names(phase_boxplot(&bad, &t, 1.5), "gammas", "phase boxplot");
}
