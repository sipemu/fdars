//! Landmarks on grid points, registration without landmarks, and warps that decreased or left the
//! domain (GH #140).

use fdars_core::error::FdarError;
use fdars_core::landmark::{
    detect_and_register, detect_landmarks, landmark_register, try_detect_and_register,
    try_landmark_register, Landmark, LandmarkKind,
};
use fdars_core::matrix::FdMatrix;
use fdars_core::warping::{normalize_warp, psi_to_gam, try_normalize_warp, try_psi_to_gam};

const ZERO: LandmarkKind = LandmarkKind::ZeroCrossing;
const INFLECTION: LandmarkKind = LandmarkKind::Inflection;

fn even(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1) as f64).collect()
}

fn integers(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64).collect()
}

fn positions(curve: &[f64], argvals: &[f64], kind: LandmarkKind) -> Vec<f64> {
    let found: Vec<Landmark> = detect_landmarks(curve, argvals, kind, 0.0);
    assert!(found.iter().all(|l| l.kind == kind && l.prominence == 0.0));
    found.iter().map(|l| l.position).collect()
}

fn zeros(curve: &[f64]) -> Vec<f64> {
    positions(curve, &integers(curve.len()), ZERO)
}

/// Curve on 0, 1, 2, ... with the given second differences at its interior points.
fn with_second_differences(d2: &[f64]) -> Vec<f64> {
    let mut curve = vec![0.0, 0.0];
    for (j, d) in d2.iter().enumerate() {
        curve.push(d + 2.0 * curve[j + 1] - curve[j]);
    }
    curve
}

fn inflections(d2: &[f64]) -> Vec<f64> {
    let curve = with_second_differences(d2);
    positions(&curve, &integers(curve.len()), INFLECTION)
}

fn matrix(rows: &[Vec<f64>]) -> FdMatrix {
    let mut x = FdMatrix::zeros(rows.len(), rows[0].len());
    for (i, row) in rows.iter().enumerate() {
        for (j, v) in row.iter().enumerate() {
            x[(i, j)] = *v;
        }
    }
    x
}

fn bump(t: &[f64], center: f64) -> Vec<f64> {
    t.iter()
        .map(|s| (-((s - center) / 0.1).powi(2)).exp())
        .collect()
}

fn assert_warp(gamma: &[f64], start: f64, end: f64, what: &str) {
    assert_eq!(gamma[0], start, "{what}: start");
    assert_eq!(gamma[gamma.len() - 1], end, "{what}: end");
    for (j, w) in gamma.windows(2).enumerate() {
        assert!(w[1] >= w[0], "{what}: decreases at {j}: {gamma:?}");
    }
}

// ─── Landmark detection ─────────────────────────────────────────────────────

#[test]
fn zero_crossing_on_a_grid_point() {
    assert_eq!(zeros(&[-2.0, -1.0, 0.0, 1.0, 2.0]), [2.0]);
    assert_eq!(zeros(&[2.0, 1.0, 0.0, -3.0, -2.0]), [2.0]);
    assert_eq!(zeros(&[1.0, -0.0, -1.0]), [1.0], "negative zero");
    let landmark = &detect_landmarks(&[-1.0, 0.0, 5.0], &[0.0, 0.3, 1.0], ZERO, 0.0)[0];
    assert_eq!((landmark.position, landmark.value), (0.3, 0.0));
}

#[test]
fn a_run_of_zeros_is_one_crossing_in_its_middle() {
    assert_eq!(zeros(&[-1.0, 0.0, 0.0, 0.0, 1.0]), [2.0]);
    assert_eq!(zeros(&[-1.0, 0.0, 0.0, 1.0]), [1.5]);
    // The middle in time, not in index.
    let t = [0.0, 1.0, 2.0, 5.0, 6.0];
    assert_eq!(positions(&[1.0, 0.0, 0.0, 0.0, -1.0], &t, ZERO), [3.0]);
}

#[test]
fn zeros_without_a_sign_change_are_no_crossing() {
    assert!(zeros(&[1.0, 0.0, 1.0]).is_empty(), "touched from above");
    assert!(zeros(&[-1.0, 0.0, 0.0, -2.0]).is_empty(), "from below");
    assert!(zeros(&[0.0, 1.0, 2.0]).is_empty(), "at the start");
    assert!(zeros(&[1.0, 2.0, 0.0, 0.0]).is_empty(), "at the end");
    assert!(zeros(&[0.0; 5]).is_empty(), "everywhere");
}

#[test]
fn every_crossing_is_reported_once_and_in_order() {
    // Between points, on a point, touched, on a run, between points.
    let curve = [
        1.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 3.0, 0.0, -1.0, 0.0,
    ];
    assert_eq!(zeros(&curve), [0.5, 2.0, 6.5, 8.25, 10.0]);
}

#[test]
fn very_small_values_change_sign_too() {
    // Their product underflows to 0.
    assert_eq!(zeros(&[-1e-200, 1e-200, 1.0]), [0.5]);
}

#[test]
fn sign_changes_between_grid_points_keep_their_bits() {
    let t = even(83);
    let curve: Vec<f64> = t.iter().map(|s| (17.0 * s + 0.4).sin() - 0.2).collect();
    let mut expected = Vec::new();
    for j in 0..82 {
        if curve[j] * curve[j + 1] < 0.0 {
            let share = curve[j].abs() / (curve[j].abs() + curve[j + 1].abs());
            expected.push(t[j] + share * (t[j + 1] - t[j]));
        }
    }
    assert_eq!(expected.len(), 5);
    assert_eq!(positions(&curve, &t, ZERO), expected);
}

#[test]
fn inflection_on_a_grid_point() {
    // x³ on a symmetric grid has second derivative exactly 0 at 0.
    let t = [-2.0, -1.0, 0.0, 1.0, 2.0];
    let cubic: Vec<f64> = t.iter().map(|s| s * s * s + 7.0).collect();
    let found = detect_landmarks(&cubic, &t, INFLECTION, 0.0);
    assert_eq!(found.len(), 1);
    assert_eq!((found[0].position, found[0].value), (0.0, 7.0));
}

#[test]
fn inflections_with_straight_parts() {
    // Second differences belong to the points 1, 2, ...
    assert_eq!(inflections(&[1.0, 0.0, -1.0]), [2.0]);
    assert_eq!(inflections(&[1.0, 0.0, 0.0, -1.0]), [2.5]);
    assert!(inflections(&[1.0, 0.0, 0.0, 2.0]).is_empty(), "convex");
    assert!(inflections(&[0.0, 1.0, 2.0, 0.0]).is_empty(), "at the ends");
    assert!(inflections(&[0.0; 4]).is_empty(), "a line");
    assert_eq!(inflections(&[1.0, -1.0, 0.0, 1.0]), [1.5, 3.0]);
    // The value lies on the straight part.
    let curve = with_second_differences(&[1.0, 0.0, 0.0, -1.0]);
    let found = detect_landmarks(&curve, &integers(6), INFLECTION, 0.0);
    assert_eq!(found[0].value, 0.5 * (curve[2] + curve[3]));
}

#[test]
fn registration_uses_a_crossing_on_a_grid_point() {
    let t = even(41);
    let line = |c: f64| t.iter().map(|s| s - c).collect::<Vec<f64>>();
    let r = detect_and_register(&matrix(&[line(t[16]), line(t[24])]), &t, ZERO, 0.0, 1);
    assert_eq!(r.target_landmarks.len(), 1);
    assert!((r.target_landmarks[0] - 0.5).abs() < 1e-12);
    for i in 0..2 {
        assert!(r.registered[(i, 20)].abs() < 1e-12, "curve {i}");
    }
}

// ─── Registration ───────────────────────────────────────────────────────────

#[test]
fn a_curve_without_landmarks_is_reported() {
    let t = even(51);
    let rows = [bump(&t, 0.4), t.clone(), bump(&t, 0.6)];
    let x = matrix(&rows);
    let peak = LandmarkKind::Peak;

    // The plain function registers nothing; its empty target says so.
    let r = detect_and_register(&x, &t, peak, 0.1, 1);
    assert_eq!(r.registered, x);
    for i in 0..3 {
        assert_eq!(r.gammas.row(i), t);
    }
    assert!(r.target_landmarks.is_empty());
    let counts: Vec<usize> = r.landmarks.iter().map(Vec::len).collect();
    assert_eq!(counts, [1, 0, 1]);

    let error = try_detect_and_register(&x, &t, peak, 0.1, 1).unwrap_err();
    assert!(matches!(
        error,
        FdarError::InvalidParameter {
            parameter: "data",
            ..
        }
    ));
    assert!(error.to_string().contains("curve 1"), "{error}");

    // No landmark in any curve, and a kind that is never detected.
    let flat = matrix(&[t.clone(), t.clone()]);
    assert!(try_detect_and_register(&flat, &t, peak, 0.1, 1).is_err());
    assert!(matches!(
        try_detect_and_register(&x, &t, LandmarkKind::Custom, 0.1, 1).unwrap_err(),
        FdarError::InvalidParameter {
            parameter: "kind",
            ..
        }
    ));
}

#[test]
fn registration_with_landmarks_in_every_curve_is_no_error() {
    let t = even(51);
    let twice: Vec<f64> = bump(&t, 0.2)
        .iter()
        .zip(bump(&t, 0.7))
        .map(|(a, b)| a + b)
        .collect();
    let x = matrix(&[bump(&t, 0.4), twice]);
    // Two are asked for, one curve has only one: one is used, and the target says so.
    let r = try_detect_and_register(&x, &t, LandmarkKind::Peak, 0.1, 2).unwrap();
    assert_eq!(r.target_landmarks.len(), 1);
    assert_eq!(r, detect_and_register(&x, &t, LandmarkKind::Peak, 0.1, 2));
    // Nothing asked for, nothing done.
    let flat = matrix(&[t.clone(), t.clone()]);
    let r = try_detect_and_register(&flat, &t, LandmarkKind::Peak, 0.1, 0).unwrap();
    assert_eq!(r.registered, flat);
}

#[test]
fn landmarks_for_another_number_of_curves() {
    let t = even(51);
    let x = matrix(&[bump(&t, 0.4), bump(&t, 0.6)]);
    let marks = [vec![0.4]];
    let r = landmark_register(&x, &t, &marks, None);
    assert_eq!(r.registered, x);
    assert_eq!(r.landmarks.len(), 1);
    assert!(try_landmark_register(&x, &t, &marks, None).is_err());
}

// ─── Warps ──────────────────────────────────────────────────────────────────

#[test]
fn psi_to_gam_does_not_decrease() {
    let issue = [0.0, 1.0, 0.67, 0.67, 0.67];
    let cases: [(&str, &[f64], Vec<f64>); 6] = [
        ("issue, even grid", &issue, even(5)),
        ("issue, uneven grid", &issue, vec![0.0, 0.5, 0.6, 0.8, 1.0]),
        ("drop inside", &[1.0, 3.0, 0.0, 0.0, 1.0, 1.0], even(6)),
        ("drop at the start", &[3.0, 0.0, 0.0, 1.0, 1.0], even(5)),
        ("drop at the end", &[1.0, 1.0, 3.0, 0.0, 0.0], even(5)),
        (
            "below the start",
            &[1.0, 0.1, 0.1, 1.0, 1.0],
            vec![0.0, 0.1, 0.7, 0.9, 1.0],
        ),
    ];
    for (what, psi, time) in cases {
        let gam = psi_to_gam(psi, &time);
        assert_warp(&gam, 0.0, 1.0, what);
        assert_eq!(try_psi_to_gam(psi, &time).unwrap(), gam);
    }
}

#[test]
fn normalize_warp_stays_in_the_domain() {
    let t = [2.0, 2.5, 3.0, 3.5, 4.0];
    let cases = [
        ([2.0, 2.5, 4.5, 3.5, 4.0], [2.0, 2.5, 4.0, 4.0, 4.0]),
        ([2.0, 2.5, 3.0, 4.1, 4.0], [2.0, 2.5, 3.0, 4.0, 4.0]),
        ([9.0, 1.0, 3.0, 2.8, 9.0], [2.0, 2.0, 3.0, 3.0, 4.0]),
    ];
    for (input, expected) in cases {
        let (mut plain, mut fallible) = (input, input);
        normalize_warp(&mut plain, &t);
        try_normalize_warp(&mut fallible, &t).unwrap();
        assert_eq!(plain, expected);
        assert_eq!(fallible, expected);
    }
}
