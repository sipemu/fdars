//! Lomb-Scargle power on a long, evenly spaced frequency grid (GH #153).
//!
//! The direct sums cost `O(n * frequencies)`, and the grid grows with the series. The power only
//! needs the sums of `y * exp(i w t)` and `exp(2 i w t)` over the observations (Press & Rybicki
//! 1989). On an evenly spaced frequency grid each is a nonuniform FFT: the values are spread
//! with a Gaussian over a fine even grid, transformed, and divided by the transform of the
//! Gaussian (Greengard & Lee 2004). With 24 points per value the relative error is about 1e-12.

use super::lomb_scargle::lomb_scargle_single_freq;
use num_complex::Complex;
use rustfft::FftPlanner;
use std::f64::consts::PI;

/// Points of the fine grid on each side of a value.
const HALF_WIDTH: usize = 12;

/// The frequencies `start + k * step` for `k < count`.
#[derive(Clone, Copy)]
pub(super) struct FrequencyGrid {
    pub(super) start: f64,
    pub(super) step: f64,
    pub(super) count: usize,
}

impl FrequencyGrid {
    pub(super) fn frequency(&self, k: usize) -> f64 {
        self.start + k as f64 * self.step
    }

    pub(super) fn frequencies(&self) -> Vec<f64> {
        (0..self.count).map(|k| self.frequency(k)).collect()
    }

    fn doubled(&self) -> Self {
        Self {
            start: 2.0 * self.start,
            step: 2.0 * self.step,
            count: self.count,
        }
    }
}

/// `sum_j weights[j] * exp(2 pi i f t_j)` for each frequency `f` of the grid.
fn exponential_sums(
    times: &[f64],
    weights: impl Iterator<Item = f64>,
    grid: FrequencyGrid,
) -> Vec<Complex<f64>> {
    let size = (2 * grid.count).next_power_of_two().max(4 * HALF_WIDTH);
    let ratio = size as f64 / grid.count as f64;
    let tau = PI * HALF_WIDTH as f64 / ((grid.count as f64).powi(2) * ratio * (ratio - 0.5));
    let cell = 2.0 * PI / size as f64;
    // Frequencies are counted from the middle of the grid, where the Gaussian is most accurate.
    let half = grid.count / 2;
    let middle = grid.frequency(half);

    let mut fine = vec![Complex::new(0.0, 0.0); size];
    for (&t, weight) in times.iter().zip(weights) {
        let value = Complex::from_polar(weight, 2.0 * PI * (middle * t).fract());
        let position = (grid.step * t).rem_euclid(1.0) * size as f64;
        let nearest = position.floor();
        for offset in 0..2 * HALF_WIDTH {
            let point = nearest + offset as f64 + 1.0 - HALF_WIDTH as f64;
            let distance = (position - point) * cell;
            let index = (point as i64).rem_euclid(size as i64) as usize;
            fine[index] += value * (-distance * distance / (4.0 * tau)).exp();
        }
    }
    FftPlanner::new().plan_fft_inverse(size).process(&mut fine);

    let scale = (PI / tau).sqrt() / size as f64;
    (0..grid.count)
        .map(|k| {
            let from_middle = k as f64 - half as f64;
            fine[(k + size - half) % size] * (scale * (from_middle * from_middle * tau).exp())
        })
        .collect()
}

/// Lomb-Scargle power at each frequency of the grid, in `O(n + F log F)` for `F` frequencies.
///
/// Equals [`lomb_scargle_single_freq`] up to rounding.
pub(super) fn lomb_scargle_on_grid(
    times: &[f64],
    values: &[f64],
    mean_y: f64,
    var_y: f64,
    grid: FrequencyGrid,
) -> Vec<f64> {
    if var_y <= 0.0 {
        return vec![0.0; grid.count];
    }
    let n = times.len() as f64;
    // The power does not depend on the origin of time; near 0 the phases are most accurate.
    let origin = times.iter().copied().fold(f64::INFINITY, f64::min);
    let shifted: Vec<f64> = times.iter().map(|t| t - origin).collect();
    let signal = exponential_sums(&shifted, values.iter().map(|y| y - mean_y), grid);
    let window = exponential_sums(&shifted, times.iter().map(|_| 1.0), grid.doubled());

    signal
        .iter()
        .zip(&window)
        .enumerate()
        .map(|(k, (y, w))| {
            // sum of sin^2 after the phase shift tau; the sum of cos^2 is n minus this
            let sss = 0.5 * (n - w.norm());
            if sss < 1e-6 * n {
                // The sine part vanishes (0 / 0): use the formula of the direct sums.
                let omega = 2.0 * PI * grid.frequency(k);
                return lomb_scargle_single_freq(times, values, mean_y, var_y, omega);
            }
            let (sin, cos) = (0.5 * w.arg()).sin_cos();
            let sc = y.re * cos + y.im * sin;
            let ss = y.im * cos - y.re * sin;
            0.5 * (sc * sc / (n - sss) + ss * ss / sss) / var_y
        })
        .collect()
}
