//! Differentiation and smoothing of warps on their own time grid (GH #139).
//!
//! The Hilbert sphere representation `ψ = √γ'` needs the derivative of a warp that is known at the
//! points `argvals`. On an even grid the index gives the time and the formulas of fdasrvf and
//! fdasrsf apply, which treat every grid as even; they are kept bit for bit. On any other grid the
//! derivative, the inner products and the smoother use the true time points.

use crate::grid::{is_even_grid, relative_cell_widths};
use crate::helpers::gradient_uniform;
use crate::smoothing::nadaraya_watson;
use crate::warping::{gam_to_psi, sqrt_or_zero};

/// `argvals` rescaled to `[0, 1]`.
pub(crate) struct WarpGrid {
    /// Rescaled time points: `j / (m - 1)` on an even grid.
    pub(crate) time: Vec<f64>,
    /// Step of an even grid, `None` on an uneven one.
    step: Option<f64>,
    start: f64,
    domain: f64,
}

impl WarpGrid {
    /// Grid of at least two increasing points.
    pub(crate) fn new(argvals: &[f64]) -> Self {
        let m = argvals.len();
        let start = argvals[0];
        let domain = argvals[m - 1] - start;
        if is_even_grid(argvals) {
            return Self {
                time: (0..m).map(|j| j as f64 / (m - 1) as f64).collect(),
                step: Some(1.0 / (m - 1) as f64),
                start,
                domain,
            };
        }
        Self {
            time: argvals.iter().map(|&t| (t - start) / domain).collect(),
            step: None,
            start,
            domain,
        }
    }

    pub(crate) fn is_even(&self) -> bool {
        self.step.is_some()
    }

    /// A warp given in units of `argvals`, rescaled to `[0, 1]`.
    pub(crate) fn to_unit(&self, gamma: &[f64]) -> Vec<f64> {
        gamma
            .iter()
            .map(|&g| (g - self.start) / self.domain)
            .collect()
    }

    /// `ψ = √γ'` of a warp on `[0, 1]`, 0 where the warp decreases.
    pub(crate) fn psi(&self, gam_01: &[f64]) -> Vec<f64> {
        match self.step {
            Some(h) => gam_to_psi(gam_01, h),
            None => sqrt_all(&gradient_uneven(gam_01, &self.time)),
        }
    }

    /// Derivative of a function on `[0, 1]`.
    pub(crate) fn gradient(&self, y: &[f64]) -> Vec<f64> {
        match self.step {
            Some(h) => gradient_uniform(y, h),
            None => gradient_uneven(y, &self.time),
        }
    }

    /// Derivative as `numpy.gradient` computes it: central differences inside, one-sided ones at
    /// the ends. On an uneven grid the central difference is the 3-point formula.
    pub(crate) fn np_gradient(&self, y: &[f64]) -> Vec<f64> {
        let m = y.len();
        let Some(h) = self.step else {
            let mut g = gradient_uneven(y, &self.time);
            g[0] = slope(y, &self.time, 0);
            g[m - 1] = slope(y, &self.time, m - 2);
            return g;
        };
        let mut g = vec![0.0; m];
        g[0] = (y[1] - y[0]) / h;
        for j in 1..m - 1 {
            g[j] = (y[j + 1] - y[j - 1]) / (2.0 * h);
        }
        g[m - 1] = (y[m - 1] - y[m - 2]) / h;
        g
    }

    /// Gaussian kernel smoother with a bandwidth of two mean grid steps.
    ///
    /// Nadaraya-Watson on an even grid. On an uneven grid its value depends on where the
    /// neighbours lie, an error of the order of the spacing whose derivative does not vanish on a
    /// finer grid. The local linear smoother used there gives lines back exactly and agrees with
    /// Nadaraya-Watson inside an even grid. Points count with the width of their cell.
    pub(crate) fn smooth(&self, y: &[f64]) -> Vec<f64> {
        let m = y.len();
        let bandwidth = 2.0 / (m - 1) as f64;
        if self.is_even() {
            return nadaraya_watson(&self.time, y, &self.time, bandwidth, "gaussian").expect(
                "time and curve have the same nonzero length and the bandwidth is positive",
            );
        }
        let widths = relative_cell_widths(&self.time).unwrap_or_else(|| vec![1.0; m]);
        self.time
            .iter()
            .map(|&t| local_linear_at(&self.time, y, &widths, t, bandwidth))
            .collect()
    }
}

/// Weighted local linear fit with a Gaussian kernel, evaluated at `t`.
fn local_linear_at(time: &[f64], y: &[f64], widths: &[f64], t: f64, bandwidth: f64) -> f64 {
    let (mut s0, mut s1, mut s2, mut r0, mut r1) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for ((&x, &v), &w) in time.iter().zip(y).zip(widths) {
        let u = (x - t) / bandwidth;
        let k = w * (-0.5 * u * u).exp();
        s0 += k;
        s1 += k * u;
        s2 += k * u * u;
        r0 += k * v;
        r1 += k * u * v;
    }
    let det = s0 * s2 - s1 * s1;
    if det > 1e-10 * s0 * s0 {
        (s2 * r0 - s1 * r1) / det
    } else {
        // Only the point itself lies within reach of the kernel.
        r0 / s0
    }
}

/// Derivative of `y` with respect to `argvals`: [`gradient_uniform`] on an even grid, 3-point
/// formulas on the true time points otherwise.
pub(crate) fn gradient_on_grid(y: &[f64], argvals: &[f64]) -> Vec<f64> {
    let m = argvals.len();
    if is_even_grid(argvals) {
        return gradient_uniform(y, (argvals[m - 1] - argvals[0]) / (m - 1) as f64);
    }
    gradient_uneven(y, argvals)
}

fn slope(y: &[f64], t: &[f64], j: usize) -> f64 {
    (y[j + 1] - y[j]) / (t[j + 1] - t[j])
}

/// 3-point derivative on at least three increasing points, written with the slopes of the
/// intervals so that a line has exactly constant slope.
///
/// Inside, it is the mean of the two neighbouring slopes weighted by the width of the opposite
/// interval, so the derivative of an increasing function is not negative there.
fn gradient_uneven(y: &[f64], t: &[f64]) -> Vec<f64> {
    let m = y.len();
    let d: Vec<f64> = (0..m - 1).map(|j| slope(y, t, j)).collect();
    let mut g = vec![0.0; m];
    g[0] = d[0] + (d[0] - d[1]) * (t[1] - t[0]) / (t[2] - t[0]);
    for j in 1..m - 1 {
        g[j] = d[j - 1] + (d[j] - d[j - 1]) * (t[j] - t[j - 1]) / (t[j + 1] - t[j - 1]);
    }
    g[m - 1] = d[m - 2] + (d[m - 2] - d[m - 3]) * (t[m - 1] - t[m - 2]) / (t[m - 1] - t[m - 3]);
    g
}

fn sqrt_all(g: &[f64]) -> Vec<f64> {
    g.iter().map(|&v| sqrt_or_zero(v)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quadratic(m: usize) -> Vec<f64> {
        (0..m)
            .map(|j| 2.0 + 3.0 * (j as f64 / (m - 1) as f64).powi(2))
            .collect()
    }

    #[test]
    fn identity_has_unit_slope_exactly() {
        let t = quadratic(41);
        let grid = WarpGrid::new(&t);
        let unit = grid.to_unit(&t);
        assert_eq!(unit, grid.time);
        assert!(grid.psi(&unit).iter().all(|&p| p == 1.0));
        assert!(grid.np_gradient(&unit).iter().all(|&p| p == 1.0));
        assert!(gradient_on_grid(&t, &t).iter().all(|&p| p == 1.0));
        for (s, u) in grid.smooth(&unit).iter().zip(&unit) {
            assert!((s - u).abs() < 1e-12);
        }
    }

    #[test]
    fn uneven_gradient_is_exact_for_parabolas() {
        let t = quadratic(15);
        let y: Vec<f64> = t.iter().map(|&s| 0.5 * s * s - s).collect();
        for (g, s) in gradient_on_grid(&y, &t).iter().zip(&t) {
            assert!((g - (s - 1.0)).abs() < 1e-11);
        }
        let reference = crate::helpers::gradient_nonuniform(&y, &t);
        for (g, r) in gradient_uneven(&y, &t).iter().zip(&reference) {
            assert!((g - r).abs() < 1e-11);
        }
    }

    #[test]
    fn even_grid_keeps_the_index_formulas() {
        let m = 31;
        let t: Vec<f64> = (0..m).map(|j| 1990.0 + j as f64 / 12.0).collect();
        let grid = WarpGrid::new(&t);
        let h = 1.0 / (m - 1) as f64;
        let gam: Vec<f64> = (0..m).map(|j| (j as f64 * h).powf(1.3)).collect();
        assert_eq!(grid.time[7], 7.0 / 30.0);
        assert_eq!(grid.psi(&gam), gam_to_psi(&gam, h));
        let smooth = nadaraya_watson(&grid.time, &gam, &grid.time, 2.0 * h, "gaussian").unwrap();
        assert_eq!(grid.smooth(&gam), smooth);
    }

    #[test]
    fn smoother_agrees_with_nadaraya_watson_inside_an_almost_even_grid() {
        let m = 61;
        let even: Vec<f64> = (0..m).map(|j| j as f64 / (m - 1) as f64).collect();
        let mut almost = even.clone();
        almost[30] += 1e-7;
        let y: Vec<f64> = even.iter().map(|&s| (6.0 * s).sin()).collect();
        let (a, b) = (
            WarpGrid::new(&even).smooth(&y),
            WarpGrid::new(&almost).smooth(&y),
        );
        for j in 12..m - 12 {
            assert!((a[j] - b[j]).abs() < 1e-5, "{j}: {} {}", a[j], b[j]);
        }
    }
}
