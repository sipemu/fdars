//! Test for a period in evenly spaced values, for the default of the functions that return a flag (GH #171).
//!
//! Confidences of period detectors say how well the best period fits. For noise they are often as high as for a season, so that no
//! limit separates the two. This test asks instead how often white noise has a peak as high as the one of the series.

use super::lomb_grid::{lomb_scargle_on_grid, FrequencyGrid};
use super::lomb_scargle::baluev_probability;
use crate::inference::dist::f_sf;
use std::f64::consts::PI;

/// Share of white noise series in which a sinusoid may be significant.
const LEVEL_SINUSOID: f64 = 0.04;
/// Share of white noise series in which a repeated shape may be significant.
const LEVEL_SHAPE: f64 = 0.01;
/// Shorter series are never seasonal: too little is left of them without the trend.
const MIN_VALUES: usize = 8;
/// Parts of a series that are smaller than this share of it are rounding errors.
pub(super) const ROUNDING: f64 = 1e-12;

/// Whether evenly spaced values have a period, at a level of 5 % for white noise.
///
/// A parabola is removed first. The series has a period if a sinusoid or a repeated shape is significant. The two levels
/// add up to 5 %. The result does not depend on the level and the units of the values.
pub(super) fn has_period(values: &[f64]) -> bool {
    values.len() >= MIN_VALUES
        && without_parabola(values)
            .is_some_and(|rest| has_sinusoid(&rest) || has_repeated_shape(&rest))
}

/// Residuals of the least-squares parabola, up to a factor. `None` if only rounding errors are left.
fn without_parabola(values: &[f64]) -> Option<Vec<f64>> {
    let largest = |y: &[f64]| y.iter().fold(0.0, |a: f64, v| a.max(v.abs()));
    let n = values.len();
    let mut rest: Vec<f64> = values.iter().map(|v| v - values[0]).collect();
    let unit = largest(&rest);
    if unit == 0.0 || !unit.is_finite() {
        return None;
    }
    for r in &mut rest {
        *r /= unit;
    }

    // Orthogonal polynomials on the grid
    let middle = (n - 1) as f64 / 2.0;
    let mean_square = (n * n - 1) as f64 / 12.0;
    let polynomials = [
        |_: f64, _: f64| 1.0,
        |t: f64, _: f64| t,
        |t: f64, mean_square: f64| t * t - mean_square,
    ];
    // The second round removes the rounding errors of the first one.
    for polynomial in polynomials.iter().chain(&polynomials) {
        let p = |i: usize| polynomial(i as f64 - middle, mean_square);
        let norm: f64 = (0..n).map(|i| p(i) * p(i)).sum();
        let slope = rest.iter().enumerate().map(|(i, r)| p(i) * r).sum::<f64>() / norm;
        for (i, r) in rest.iter_mut().enumerate() {
            *r -= slope * p(i);
        }
    }
    (largest(&rest) > ROUNDING * (largest(values) / unit)).then_some(rest)
}

/// Whether a peak of the Lomb-Scargle power for periods from 2 points to half the series is significant (Baluev 2008).
///
/// The power at the lowest frequency does not count if it rises further below: this is what a curved trend looks like.
fn has_sinusoid(rest: &[f64]) -> bool {
    let n = rest.len();
    let length = n as f64;
    // Steps of a quarter of the width of a peak; the last frequency is 0.5.
    let grid = FrequencyGrid {
        start: 1.5 / length,
        step: 0.25 / length,
        count: 2 * n - 5,
    };
    let times: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let variance = rest.iter().map(|r| r * r).sum::<f64>() / (length - 1.0);
    let power = lomb_scargle_on_grid(&times, rest, 0.0, variance, grid);
    let highest = (1..power.len())
        .filter(|&k| power[k] > power[k - 1] && power.get(k + 1).map_or(true, |p| power[k] >= *p))
        .map(|k| power[k])
        .fold(0.0, f64::max);

    let share = (2.0 * highest / (length - 1.0)).clamp(0.0, 1.0);
    let spread = ((length * length - 1.0) / 12.0).sqrt();
    let width = (4.0 * PI).sqrt() * spread * (0.5 - grid.start);
    // The parabola takes two degrees of freedom more than the mean.
    baluev_probability(share, length - 2.0, width, grid.count) < LEVEL_SINUSOID
}

/// Whether the mean cycle of some whole period explains a significant part of the variance.
///
/// Finds narrow peaks, whose variance is spread over many harmonics. Periods need three cycles: two outliers are not a
/// season. An F test for each period, with the level divided by their number. The time grows with the square of the length.
fn has_repeated_shape(rest: &[f64]) -> bool {
    let running_sum = |term: fn(f64) -> f64| -> Vec<f64> {
        rest.iter()
            .scan(0.0, |sum, &r| {
                *sum += term(r);
                Some(*sum)
            })
            .collect()
    };
    let (values, squares) = (running_sum(|r| r), running_sum(|r| r * r));
    let longest = rest.len() / 3;
    let mut sums = vec![0.0; longest];
    (2..=longest).any(|period| {
        // With complete cycles a single outlier is never significant.
        let cycles = rest.len() / period;
        let used = cycles * period;
        let sums = &mut sums[..period];
        sums.fill(0.0);
        for cycle in rest[..used].chunks_exact(period) {
            for (s, r) in sums.iter_mut().zip(cycle) {
                *s += r;
            }
        }
        let of_mean = values[used - 1].powi(2) / used as f64;
        let total = squares[used - 1] - of_mean;
        let between = sums.iter().map(|s| s * s).sum::<f64>() / cycles as f64 - of_mean;
        let (d1, d2) = ((period - 1) as f64, (used - period - 2) as f64);
        let within = (total - between).max(f64::EPSILON * total);
        f_sf(between / d1 / (within / d2), d1, d2) * ((longest - 1) as f64) < LEVEL_SHAPE
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seasonal::{matrix_profile_seasonality, ssa_seasonality};
    use rand::prelude::*;
    use rand_distr::StandardNormal;

    fn noise(n: usize, seed: u64) -> Vec<f64> {
        let mut rng = StdRng::seed_from_u64(seed);
        (0..n).map(|_| rng.sample(StandardNormal)).collect()
    }

    fn wave(i: usize, period: f64) -> f64 {
        (2.0 * PI * i as f64 / period).sin()
    }

    /// The flags of both functions without a threshold.
    fn flags(y: &[f64], window: Option<usize>) -> [bool; 2] {
        [
            ssa_seasonality(y, window, None).0,
            matrix_profile_seasonality(y, window, None).0,
        ]
    }

    #[test]
    fn white_noise_is_rarely_seasonal() {
        for (n, window) in [
            (12, None),
            (20, None),
            (40, None),
            (60, Some(10)),
            (80, Some(5)),
        ] {
            let mut count = [0; 2];
            for seed in 0..200 {
                let flags = flags(&noise(n, seed), window);
                (0..2).for_each(|k| count[k] += usize::from(flags[k]));
            }
            // 5 % are 10; 19 is 3 standard deviations more
            assert!(count.iter().all(|&c| c <= 19), "{n} {window:?} {count:?}");
        }
    }

    #[test]
    fn the_level_is_used() {
        let count = (0..2000).filter(|&s| has_period(&noise(100, s))).count();
        assert!((50..=125).contains(&count), "{count} of 2000");
    }

    #[test]
    fn clear_periods_are_seasonal() {
        for seed in 0..15 {
            let e = noise(120, seed);
            let series = |f: &dyn Fn(usize) -> f64| -> Vec<f64> {
                e.iter().enumerate().map(|(i, e)| e + f(i)).collect()
            };
            // A sine, a sawtooth, a peak of one point, and a sine with a parabola and a mean far from 0
            let shapes: [&dyn Fn(usize) -> f64; 4] = [
                &|i| 2.0 * wave(i, 12.5),
                &|i| 0.4 * (i % 12) as f64,
                &|i| if i % 12 == 4 { 6.0 } else { 0.0 },
                &|i| 2.0 * wave(i, 12.5) + 1000.0 + 0.002 * (i * i) as f64,
            ];
            for (k, shape) in shapes.into_iter().enumerate() {
                assert_eq!(flags(&series(shape), None), [true; 2], "{k} {seed}");
            }
        }
    }

    #[test]
    fn series_without_a_period_are_not_seasonal() {
        for n in [6, 7, 8, 30, 100] {
            let x = |i: usize| i as f64;
            let shapes: [&dyn Fn(usize) -> f64; 5] = [
                &|_| 0.1,
                &|i| 1e6 + 0.1 * x(i),
                &|i| 0.3 * x(i) * x(i) - 7.7 * x(i) + 3.3,
                &|i| f64::from(u8::from(i == n / 2)),
                &|i| 1e-3 * f64::from(u8::from(i == n - 1)) + 5.0,
            ];
            for (k, shape) in shapes.into_iter().enumerate() {
                let y: Vec<f64> = (0..n).map(shape).collect();
                assert_eq!(flags(&y, None), [false; 2], "{n} {k}");
            }
        }
        // `ssa` finds a period in the rounding errors of a curved trend.
        let y: Vec<f64> = (0..200).map(|i| (i as f64 / 200.0).powi(3)).collect();
        assert!(!ssa_seasonality(&y, None, None).0);
        // Too short
        let y: Vec<f64> = (0..7).map(|i| f64::from(i % 2)).collect();
        assert_eq!(flags(&y, None), [false; 2]);
    }

    #[test]
    fn flags_do_not_depend_on_level_and_units() {
        let mut seasonal = 0;
        for seed in 0..60 {
            let mut y = noise(80, seed);
            for (i, v) in y.iter_mut().enumerate() {
                *v += 0.6 * wave(i, 9.3);
            }
            let expected = flags(&y, None);
            seasonal += usize::from(expected[0]);
            for (factor, level) in [(1.0, 1e3), (1.0, -1e6), (2f64.powi(-60), 0.0), (-1e9, 1e10)] {
                let z: Vec<f64> = y.iter().map(|v| factor * v + level).collect();
                assert_eq!(flags(&z, None), expected, "{seed} {factor} {level}");
            }
        }
        // Both cases occur
        assert!((10..=50).contains(&seasonal), "{seasonal}");
    }

    #[test]
    fn a_threshold_uses_only_the_confidence() {
        for seed in 0..30 {
            let y = noise(60, seed);
            for threshold in [0.1, 0.4, 0.9] {
                let (flag, period, confidence) = ssa_seasonality(&y, None, Some(threshold));
                assert_eq!(flag, period > 0.0 && confidence >= threshold);
                let default = ssa_seasonality(&y, None, None);
                assert_eq!((period, confidence), (default.1, default.2));

                let (flag, period, confidence) =
                    matrix_profile_seasonality(&y, None, Some(threshold));
                assert_eq!(flag, period > 0.0 && confidence >= threshold);
                let default = matrix_profile_seasonality(&y, None, None);
                assert_eq!((period, confidence), (default.1, default.2));
            }
        }
    }

    #[test]
    fn the_parabola_is_the_least_squares_one() {
        let y = noise(37, 1);
        let trend = |i: usize| 5.0 - 3.0 * i as f64 + 0.25 * (i * i) as f64;
        let z: Vec<f64> = y.iter().enumerate().map(|(i, v)| v + trend(i)).collect();
        let (a, b) = (without_parabola(&y).unwrap(), without_parabola(&z).unwrap());
        // The same residuals up to a factor, and orthogonal to 1, t and t^2
        let ratio = a[0] / b[0];
        for (a, b) in a.iter().zip(&b) {
            assert!((a - ratio * b).abs() < 1e-9);
        }
        for power in 0..3 {
            let dot = |(i, r): (usize, &f64)| r * (i as f64 / 37.0).powi(power);
            assert!(a.iter().enumerate().map(dot).sum::<f64>().abs() < 1e-12);
        }
    }
}
