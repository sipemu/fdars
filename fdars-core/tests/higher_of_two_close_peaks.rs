//! `detect_peaks` with a minimum distance keeps the higher of two close peaks (GH #174).

use fdars_core::matrix::FdMatrix;
use fdars_core::seasonal::detect_peaks;

/// Times of the peaks of a curve on the points 0, 1, 2, ...
fn times(curve: &[f64], min_distance: Option<f64>) -> Vec<f64> {
    let t: Vec<f64> = (0..curve.len()).map(|j| j as f64).collect();
    let data = FdMatrix::from_column_major(curve.to_vec(), 1, curve.len()).unwrap();
    let r = detect_peaks(&data, &t, min_distance, None, false, None);
    r.peaks[0].iter().map(|p| p.time).collect()
}

#[test]
fn higher_of_two_close_peaks_is_kept() {
    let low_first = [0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    assert_eq!(times(&low_first, None), [1.0, 3.0, 8.0]);
    assert_eq!(times(&low_first, Some(2.0)), [1.0, 3.0, 8.0]);
    assert_eq!(times(&low_first, Some(3.0)), [3.0, 8.0]);
    let high_first = [0.0, 2.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    assert_eq!(times(&high_first, Some(3.0)), [1.0, 8.0]);
}

/// Of peaks with the same height the earlier one is kept, also for flat tops.
#[test]
fn earlier_of_two_equal_peaks_is_kept() {
    assert_eq!(times(&[0.0, 1.0, 0.0, 1.0, 0.0, 0.0], Some(3.0)), [1.0]);
    let flat = [0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0];
    assert_eq!(times(&flat, Some(4.0)), [2.0]);
}

/// Whatever the curve, the highest peak is found, and peaks have at least the distance.
#[test]
fn highest_peak_is_never_dropped() {
    let mut state = 1_u64;
    let mut value = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (state >> 40) as f64
    };
    for _ in 0..200 {
        let curve: Vec<f64> = (0..40).map(|_| value()).collect();
        let height = |t: &f64| curve[*t as usize];
        let highest = times(&curve, None).iter().map(height).fold(0.0, f64::max);
        for distance in [3.0, 6.0, 11.0] {
            let kept = times(&curve, Some(distance));
            assert!(kept.windows(2).all(|w| w[1] - w[0] >= distance));
            assert_eq!(kept.iter().map(height).fold(0.0, f64::max), highest);
        }
    }
}

/// Rising peaks: 7 removes 5, so 3 is far enough from the next kept one, and so on.
#[test]
fn rising_peaks_do_not_remove_each_other_in_a_chain() {
    let curve = [0.0, 1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0];
    assert_eq!(times(&curve, Some(3.0)), [3.0, 7.0]);
}
