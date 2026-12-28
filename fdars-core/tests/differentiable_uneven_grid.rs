//! The differentiable amplitude distance on uneven points (GH #134).

use fdars_core::alignment::try_amplitude_distance_at_warp_generic;

/// The curve `3 t` has the square root slope `sqrt(3)` on every grid, and `t^2` the slope `2 t` inside.
#[test]
fn slopes_use_the_true_steps() {
    let t = [0.0, 0.1, 0.3, 0.7, 1.5];
    let line: Vec<f64> = t.iter().map(|s| 3.0 * s).collect();
    let q = [3.0f64.sqrt(); 5];
    let d = try_amplitude_distance_at_warp_generic(&q, &line, &t, &t, &[1.0; 5]).unwrap();
    assert!(d < 1e-12, "{d}");
    let square: Vec<f64> = t.iter().map(|s| s * s).collect();
    let q: Vec<f64> = t.iter().map(|s| (2.0 * s).sqrt()).collect();
    let inside = [0.0, 1.0, 1.0, 1.0, 0.0];
    let d = try_amplitude_distance_at_warp_generic(&q, &square, &t, &t, &inside).unwrap();
    assert!(d < 1e-12, "{d}");
}
