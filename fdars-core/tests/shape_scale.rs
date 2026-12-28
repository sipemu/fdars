//! Scale is removed by `ShapeQuotient::ReparameterizationTranslationScale`. Found by a documentation example (GH #119).

use fdars_core::alignment::{
    orbit_representative, shape_distance, shape_mean, shape_self_distance_matrix, ShapeQuotient,
};
use fdars_core::FdMatrix;

const SCALE: ShapeQuotient = ShapeQuotient::ReparameterizationTranslationScale;

fn grid() -> Vec<f64> {
    (0..101).map(|j| j as f64 / 100.0).collect()
}

fn curve(a: f64, b: f64) -> Vec<f64> {
    grid().iter().map(|t| a * (6.0 * t).sin() + b).collect()
}

/// The curves were divided by the norm of their SRSF. The SRSF grows with the root of the scale, so the root of
/// the scale was left: the distance between f and 3 f was 0.44.
#[test]
fn curves_that_differ_by_their_scale_have_distance_0() {
    let t = grid();
    let f = curve(1.0, 0.0);
    for (a, b) in [(3.0, 2.0), (0.01, -5.0), (1e6, 0.0)] {
        let d = shape_distance(&f, &curve(a, b), &t, SCALE, 0.0).unwrap();
        assert!(d.distance < 1e-6, "{a}: {}", d.distance);
    }
    // The scale is the total variation: 2 up, 2 down, and the ends sin(0) and sin(6).
    let total = 1.0 + 2.0 + (1.0 + 6.0_f64.sin());
    let r = orbit_representative(&curve(3.0, 2.0), &t, SCALE).unwrap();
    assert!((r.scale - 3.0 * total).abs() < 0.05, "{}", r.scale);
    // The integral of the squared SRSF of the representative is 1.
    let norm: f64 = r.representative_srsf.iter().map(|q| q * q / 100.0).sum();
    assert!((norm - 1.0).abs() < 0.02, "{norm}");
}

#[test]
fn matrix_and_mean_without_scale() {
    let t = grid();
    let curves = [curve(1.0, 0.0), curve(5.0, 1.0), curve(0.2, 9.0)];
    let mut data = FdMatrix::zeros(3, 101);
    for (i, f) in curves.iter().enumerate() {
        for j in 0..101 {
            data[(i, j)] = f[j];
        }
    }
    let d = shape_self_distance_matrix(&data, &t, SCALE, 0.0).unwrap();
    assert!(d.as_slice().iter().all(|d| d.abs() < 1e-6));
    let mean = shape_mean(&data, &t, SCALE, 0.0, 10, 1e-4).unwrap();
    let one = orbit_representative(&curves[0], &t, SCALE).unwrap();
    for i in 0..3 {
        for j in 0..101 {
            // The same curve three times. The mean curve is rebuilt from its SRSF, so it is less exact.
            assert!((mean.aligned_data[(i, j)] - mean.aligned_data[(0, j)]).abs() < 1e-6);
            assert!((mean.aligned_data[(i, j)] - one.representative[j]).abs() < 0.02);
        }
    }
}
