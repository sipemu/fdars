//! Rotations of closed curves across the start (GH #175).

use fdars_core::alignment::{
    elastic_align_pair_closed, elastic_align_pair_closed_with_options, ClosedAlignConfig,
    ClosedEndPoint,
};
use std::f64::consts::TAU;

/// One period of a closed curve that starts `start` samples late.
fn closed_curve(period: usize, start: usize, len: usize) -> Vec<f64> {
    let value = |j: usize| {
        let x = TAU * ((j + start) % period) as f64 / period as f64;
        x.sin() + 0.4 * (2.0 * x).cos()
    };
    (0..len).map(value).collect()
}

/// The rotation that undoes a shift is known, on both sides of the start.
#[test]
fn closed_rotation_is_found_across_the_start() {
    for m in [80, 90] {
        let t: Vec<f64> = (0..m).map(|j| j as f64 / (m - 1) as f64).collect();
        let f1 = closed_curve(m, 0, m);
        let step = m / 20;
        for start in [1, step, m - step, m - 1] {
            let r = elastic_align_pair_closed(&f1, &closed_curve(m, start, m), &t, 0.0).unwrap();
            assert_eq!(r.optimal_rotation, m - start, "{m} {start}");
            assert!(r.distance < 1e-6, "{m} {start}: {}", r.distance);
        }
    }
}

#[test]
fn closed_rotation_across_the_start_with_a_repeated_point() {
    let m = 81;
    let t: Vec<f64> = (0..m).map(|j| j as f64 / (m - 1) as f64).collect();
    let mut options = ClosedAlignConfig::default();
    options.end_point = ClosedEndPoint::Detect;
    let (f1, f2) = (closed_curve(80, 0, m), closed_curve(80, 1, m));
    let r = elastic_align_pair_closed_with_options(&f1, &f2, &t, &options).unwrap();
    assert_eq!((r.optimal_rotation, r.rotation_period), (79, 80));
    assert!(r.distance < 1e-6, "{}", r.distance);
}
