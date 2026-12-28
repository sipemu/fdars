//! Closed curves that repeat the first point at the end are recognised without an option (GH #175).

use fdars_core::alignment::{
    elastic_align_pair_closed, elastic_align_pair_closed_with_config,
    elastic_align_pair_closed_with_options, elastic_distance_closed, karcher_mean_closed,
    karcher_mean_closed_with_config, ClosedAlignConfig, ClosedEndPoint, WarpOptimConfig,
};
use fdars_core::matrix::FdMatrix;
use std::f64::consts::TAU;

/// `len` points of a curve of period `period`, starting `start` points late.
fn closed_curve(period: usize, start: usize, len: usize) -> Vec<f64> {
    let value = |j: usize| {
        let x = TAU * ((j + start) % period) as f64 / period as f64;
        x.sin() + 0.4 * (2.0 * x).cos()
    };
    (0..len).map(value).collect()
}

fn grid(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1) as f64).collect()
}

/// Both curves are the same closed curve, so the distance is 0 and the rotation is known.
#[test]
fn all_functions_recognise_the_repeated_point() {
    assert_eq!(
        ClosedAlignConfig::default().end_point,
        ClosedEndPoint::Detect
    );
    let t = grid(61);
    let (f1, f2) = (closed_curve(60, 0, 61), closed_curve(60, 22, 61));
    let classic = elastic_align_pair_closed(&f1, &f2, &t, 0.0).unwrap();
    assert_eq!(
        (classic.optimal_rotation, classic.rotation_period),
        (38, 60)
    );
    assert!(classic.distance < 1e-6, "{}", classic.distance);
    assert!(elastic_distance_closed(&f1, &f2, &t, 0.0).unwrap() < 1e-6);
    let config = WarpOptimConfig::default();
    let with_config = elastic_align_pair_closed_with_config(&f1, &f2, &t, &config).unwrap();
    assert_eq!(
        (with_config.optimal_rotation, with_config.rotation_period),
        (38, 60)
    );

    // The old results are available, and they are not better.
    let mut options = ClosedAlignConfig::default();
    options.end_point = ClosedEndPoint::Separate;
    let old = elastic_align_pair_closed_with_options(&f1, &f2, &t, &options).unwrap();
    assert_eq!(old.rotation_period, 61);
    assert!(old.distance > 0.01, "{}", old.distance);
}

#[test]
fn means_recognise_the_repeated_point() {
    let t = grid(41);
    let mut x = FdMatrix::zeros(3, 41);
    for (i, start) in [0, 10, 25].into_iter().enumerate() {
        for (j, v) in closed_curve(40, start, 41).into_iter().enumerate() {
            x[(i, j)] = v;
        }
    }
    let config = WarpOptimConfig::default();
    for r in [
        karcher_mean_closed(&x, &t, 5, 1e-6, 0.0).unwrap(),
        karcher_mean_closed_with_config(&x, &t, 5, 1e-6, &config).unwrap(),
    ] {
        assert_eq!(r.rotations, [0, 30, 15]);
        assert_eq!(r.rotation_periods, [41, 40, 40]);
        for i in 0..3 {
            for j in 0..41 {
                assert!((r.aligned_data[(i, j)] - x[(0, j)]).abs() < 1e-6, "{i} {j}");
            }
        }
    }
}

/// Different curves: the rotation without the repeated point is used only if it gives a smaller distance.
#[test]
fn distances_of_other_curves_do_not_become_larger() {
    let t = grid(31);
    let mut options = ClosedAlignConfig::default();
    options.end_point = ClosedEndPoint::Separate;
    let mut smaller = 0;
    for start in 0..15 {
        let f1: Vec<f64> = t.iter().map(|t| (TAU * t).sin()).collect();
        let f2 = closed_curve(30, 2 * start, 31);
        let new = elastic_distance_closed(&f1, &f2, &t, 0.0).unwrap();
        let old = elastic_align_pair_closed_with_options(&f1, &f2, &t, &options)
            .unwrap()
            .distance;
        assert!(new <= old, "{start}: {new} {old}");
        smaller += usize::from(new < old);
    }
    assert!(smaller > 5, "{smaller}");
}

/// Without a repeated point the option makes no difference.
#[test]
fn curves_without_a_repeated_point_do_not_change() {
    let t = grid(50);
    let (f1, f2) = (closed_curve(50, 0, 50), closed_curve(50, 17, 50));
    let mut options = ClosedAlignConfig::default();
    options.end_point = ClosedEndPoint::Separate;
    let old = elastic_align_pair_closed_with_options(&f1, &f2, &t, &options).unwrap();
    assert_eq!(elastic_align_pair_closed(&f1, &f2, &t, 0.0).unwrap(), old);
    assert_eq!((old.optimal_rotation, old.rotation_period), (33, 50));
}
