//! Sinusoids of a series one after the other, each removed at its own period (GH #147).
//!
//! The largest value of the periodogram gives a frequency of the FFT, `k` cycles over the
//! series. The sinusoid itself may lie up to half a cycle beside it. Its place follows from the
//! Fourier coefficients at `k - 1`, `k` and `k + 1`, which are 0 beside a sinusoid with exactly `k`
//! cycles, no matter which other whole cycles the series has. Sinusoids that do not cover
//! whole cycles leak into each other; they are therefore fitted jointly.
//!
//! The FFT frequency is kept if the coefficients do not show a different one ([`Tones::on_bin`]).

use super::period::estimate_period_fft;
use super::strength::seasonal_strength_variance;
use super::{fit_and_subtract_sinusoid, DetectedPeriod};
use crate::linalg::cholesky_solve;
use crate::matrix::FdMatrix;
use num_complex::Complex;
use rustfft::FftPlanner;
use std::f64::consts::PI;

/// Largest distance in cycles between a sinusoid and its FFT frequency.
const MAX_SHIFT: f64 = 0.75;

/// Most sinusoids that are fitted jointly. The ones before them are then no longer changed.
const MAX_JOINT: usize = 10;

/// Most periods that [`refined_periods`] refines. The time grows faster than their square.
pub(super) const MAX_REFINED: usize = 5;

/// A sinusoid with `bin + shift` cycles over the series.
#[derive(Clone, Copy)]
struct Cycles {
    bin: usize,
    shift: f64,
    /// Period of the FFT frequency.
    bin_period: f64,
}

impl Cycles {
    fn total(self) -> f64 {
        self.bin as f64 + self.shift
    }

    /// Between one cycle (a longer period cannot be told from a trend) and the shortest period.
    fn is_possible(self, m: usize) -> bool {
        self.shift.abs() < MAX_SHIFT && self.total() >= 1.0 && self.total() <= m as f64 / 2.0
    }

    /// Period for a series of length `span` in time.
    fn period(self, span: f64) -> f64 {
        if self.shift == 0.0 {
            self.bin_period
        } else {
            span / self.total()
        }
    }

    /// The FFT frequencies next to the sinusoid, without the mean.
    fn band(self, m: usize) -> std::ops::RangeInclusive<usize> {
        self.bin.saturating_sub(1).max(1)..=(self.bin + 1).min(m / 2)
    }
}

/// Fourier coefficients, scaled so that a sinusoid with whole cycles has its amplitude.
fn spectrum(y: &[f64]) -> Vec<Complex<f64>> {
    let m = y.len();
    let mean = y.iter().sum::<f64>() / m as f64;
    let mut buffer: Vec<Complex<f64>> = y.iter().map(|&v| Complex::new(v - mean, 0.0)).collect();
    FftPlanner::new().plan_fft_forward(m).process(&mut buffer);
    buffer.truncate(m / 2 + 1);
    for c in &mut buffer {
        *c *= 2.0 / m as f64;
    }
    buffer
}

/// Mean of `exp(2 pi i x j / m)` over `j = 0..m`.
fn mean_exponential(x: f64, m: usize) -> Complex<f64> {
    let m = m as f64;
    let below = m * (PI * x / m).sin();
    if below.abs() < 1e-12 {
        return Complex::new(1.0, 0.0);
    }
    Complex::from_polar((PI * x).sin() / below, PI * x * (m - 1.0) / m)
}

/// Coefficients at FFT frequency `j` of a cosine and a (negative) sine with `cycles`.
fn unit_waves(cycles: f64, j: usize, m: usize) -> [Complex<f64>; 2] {
    let direct = mean_exponential(cycles - j as f64, m);
    let mirrored = mean_exponential(-cycles - j as f64, m);
    [
        direct + mirrored,
        Complex::new(0.0, 1.0) * (direct - mirrored),
    ]
}

/// Least squares for columns of complex values and real coefficients.
fn least_squares(columns: &[Vec<Complex<f64>>], y: &[Complex<f64>]) -> Option<Vec<f64>> {
    let p = columns.len();
    let dot = |a: &[Complex<f64>], b: &[Complex<f64>]| -> f64 {
        a.iter()
            .zip(b)
            .map(|(a, b)| a.re * b.re + a.im * b.im)
            .sum()
    };
    let mut gram = vec![0.0; p * p];
    for i in 0..p {
        for j in 0..p {
            gram[i * p + j] = dot(&columns[i], &columns[j]);
        }
    }
    let right: Vec<f64> = columns.iter().map(|c| dot(c, y)).collect();
    cholesky_solve(&gram, &right, p).ok()
}

/// Best amplitudes for fixed cycles.
struct BandFit {
    amplitudes: Vec<f64>,
    rest: Vec<Complex<f64>>,
}

impl BandFit {
    fn misfit(&self) -> f64 {
        self.rest.iter().map(Complex::norm_sqr).sum()
    }
}

/// Fourier coefficients `y` at the FFT frequencies `bins` of a series with `m` points.
struct Band<'a> {
    bins: Vec<usize>,
    y: Vec<Complex<f64>>,
    m: usize,
    cycles: &'a [Cycles],
}

impl<'a> Band<'a> {
    fn new(spectrum: &[Complex<f64>], cycles: &'a [Cycles], m: usize) -> Self {
        let mut bins: Vec<usize> = cycles.iter().flat_map(|c| c.band(m)).collect();
        bins.sort_unstable();
        bins.dedup();
        let y = bins.iter().map(|&j| spectrum[j]).collect();
        Self { bins, y, m, cycles }
    }

    /// Cosine and sine column of each sinusoid.
    fn columns(&self, shifts: &[f64]) -> Vec<Vec<Complex<f64>>> {
        let mut out = Vec::with_capacity(3 * shifts.len());
        for (c, shift) in self.cycles.iter().zip(shifts) {
            for part in 0..2 {
                let wave = |&j| unit_waves(c.bin as f64 + shift, j, self.m)[part];
                out.push(self.bins.iter().map(wave).collect());
            }
        }
        out
    }

    /// Removes a sinusoid from the coefficients.
    fn subtract(&mut self, cycles: Cycles, amplitude: &[f64]) {
        for (&j, y) in self.bins.iter().zip(&mut self.y) {
            let [cos, sin] = unit_waves(cycles.total(), j, self.m);
            *y -= cos * amplitude[0] + sin * amplitude[1];
        }
    }

    fn fit(&self, shifts: &[f64]) -> Option<BandFit> {
        let columns = self.columns(shifts);
        let amplitudes = least_squares(&columns, &self.y)?;
        let mut rest = self.y.clone();
        for (column, a) in columns.iter().zip(&amplitudes) {
            for (r, c) in rest.iter_mut().zip(column) {
                *r -= c * a;
            }
        }
        Some(BandFit { amplitudes, rest })
    }

    /// Misfit of the best amplitudes, infinite if there are none.
    fn misfit(&self, shifts: &[f64]) -> f64 {
        self.fit(shifts).map_or(f64::INFINITY, |f| f.misfit())
    }

    /// Gauss-Newton step of the shifts in `free`; 0 for the others.
    fn step(&self, shifts: &[f64], fit: &BandFit, free: &[usize]) -> Option<Vec<f64>> {
        const H: f64 = 1e-4;
        let mut columns = self.columns(shifts);
        let moved = |by: f64| {
            let at: Vec<f64> = shifts.iter().map(|s| s + by).collect();
            self.columns(&at)
        };
        let (up, down) = (moved(H), moved(-H));
        let mut scales = Vec::with_capacity(free.len());
        for &i in free {
            let (a, b) = (fit.amplitudes[2 * i], fit.amplitudes[2 * i + 1]);
            let size = a.hypot(b);
            if size <= 0.0 {
                return None;
            }
            let slope = |q: usize, j: usize| (up[q][j] - down[q][j]) / (2.0 * H * size);
            columns.push(
                (0..self.bins.len())
                    .map(|j| slope(2 * i, j) * a + slope(2 * i + 1, j) * b)
                    .collect(),
            );
            scales.push(size);
        }
        let solution = least_squares(&columns, &fit.rest)?;
        let mut step = vec![0.0; shifts.len()];
        for ((&i, size), s) in free.iter().zip(scales).zip(&solution[2 * shifts.len()..]) {
            step[i] = s / size;
        }
        Some(step)
    }

    fn is_possible(&self, shifts: &[f64]) -> bool {
        let at = |(c, &shift): (&Cycles, &f64)| Cycles { shift, ..*c }.is_possible(self.m);
        self.cycles.iter().zip(shifts).all(at)
    }

    /// Shifts that fit best, starting from those of `cycles`. Only the ones in `free` change.
    fn refine(&self, free: &[usize]) -> Option<Vec<f64>> {
        let mut shifts: Vec<f64> = self.cycles.iter().map(|c| c.shift).collect();
        let mut fit = self.fit(&shifts)?;
        for _ in 0..50 {
            let mut step = self.step(&shifts, &fit, free)?;
            let Some((next, next_fit)) = self.descend(&shifts, &fit, &mut step) else {
                break;
            };
            let moved = step.iter().fold(0.0, |a: f64, s| a.max(s.abs()));
            shifts = next;
            fit = next_fit;
            if moved < 1e-13 {
                break;
            }
        }
        Some(shifts)
    }

    /// Halves the step until the fit is better.
    fn descend(
        &self,
        shifts: &[f64],
        fit: &BandFit,
        step: &mut [f64],
    ) -> Option<(Vec<f64>, BandFit)> {
        for _ in 0..12 {
            let next: Vec<f64> = shifts.iter().zip(step.iter()).map(|(a, b)| a + b).collect();
            if self.is_possible(&next) {
                let Some(next_fit) = self.fit(&next) else {
                    step.iter_mut().for_each(|s| *s *= 0.5);
                    continue;
                };
                if next_fit.misfit() < fit.misfit() {
                    return Some((next, next_fit));
                }
            }
            step.iter_mut().for_each(|s| *s *= 0.5);
        }
        None
    }
}

/// Shift of a new sinusoid to start from: the best of a coarse grid.
fn coarse_shift(spectrum: &[Complex<f64>], new: Cycles, m: usize) -> f64 {
    let mut best = (0.0, f64::INFINITY);
    for tenth in [0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6] {
        let shift = f64::from(tenth) / 10.0;
        let cycles = Cycles { shift, ..new };
        if !cycles.is_possible(m) {
            continue;
        }
        let misfit = Band::new(spectrum, &[cycles], m).misfit(&[shift]);
        if misfit < best.1 {
            best = (shift, misfit);
        }
    }
    best.0
}

/// `value = mean + a cos(w t) + b sin(w t) + ...` with one frequency `w` per sinusoid.
fn fit_waves(y: &[f64], argvals: &[f64], omegas: &[f64]) -> Option<(Vec<[f64; 2]>, Vec<f64>)> {
    let m = y.len() as f64;
    let mean = y.iter().sum::<f64>() / m;
    let p = 1 + 2 * omegas.len();
    let row = |t: f64, row: &mut [f64]| {
        row[0] = 1.0;
        for (pair, omega) in row[1..].chunks_exact_mut(2).zip(omegas) {
            (pair[1], pair[0]) = (omega * t).sin_cos();
        }
    };
    let mut x = vec![0.0; p];
    let mut gram = vec![0.0; p * p];
    let mut right = vec![0.0; p];
    for (&t, v) in argvals.iter().zip(y) {
        row(t, &mut x);
        for i in 0..p {
            right[i] += x[i] * (v - mean) / m;
            for j in 0..p {
                gram[i * p + j] += x[i] * x[j] / m;
            }
        }
    }
    let coef = cholesky_solve(&gram, &right, p).ok()?;
    let rest = argvals
        .iter()
        .zip(y)
        .map(|(&t, v)| {
            row(t, &mut x);
            v - (1..p).map(|i| coef[i] * x[i]).sum::<f64>()
        })
        .collect();
    let waves = coef[1..].chunks_exact(2).map(|c| [c[0], c[1]]).collect();
    Some((waves, rest))
}

/// Sinusoids whose cycles were fitted jointly.
struct JointFit {
    cycles: Vec<Cycles>,
    waves: Vec<[f64; 2]>,
    rest: Vec<f64>,
}

impl JointFit {
    /// Period of the last sinusoid, and the series without the others.
    fn last_alone(&self, argvals: &[f64], span: f64) -> (f64, FdMatrix) {
        let last = self.cycles.len() - 1;
        let period = self.cycles[last].period(span);
        let [a, b] = self.waves[last];
        let omega = 2.0 * PI / period;
        let mut single = FdMatrix::zeros(1, argvals.len());
        for (j, (r, t)) in self.rest.iter().zip(argvals).enumerate() {
            let (sin, cos) = (omega * t).sin_cos();
            single[(0, j)] = r + a * cos + b * sin;
        }
        (period, single)
    }
}

/// How a sinusoid is removed.
enum Wave {
    /// At its own period, together with others.
    Joint(JointFit),
    /// At the period of the FFT frequency.
    OnBin,
    /// The wave 1, -1, 1, ... of the shortest period, and the series without it.
    Alternating { amplitude: f64, rest: Vec<f64> },
}

/// Sum of squares around the mean.
fn sum_of_squares(y: &[f64]) -> f64 {
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    y.iter().map(|v| (v - mean).powi(2)).sum()
}

/// Periods of the sinusoids near FFT frequencies, given as (whole cycles, period), the largest first.
///
/// The FFT period stays, with the same bits, if the data do not show another one ([`Tones::on_bin`]), and
/// also after the first [`MAX_REFINED`] ones, which are too small to matter.
pub(super) fn refined_periods(y: Vec<f64>, argvals: &[f64], bins: &[(usize, f64)]) -> Vec<f64> {
    periods_and_rest(y, argvals, bins).0
}

/// The periods of [`refined_periods`], and the series without the sinusoids that were refined.
pub(super) fn periods_and_rest(
    y: Vec<f64>,
    argvals: &[f64],
    bins: &[(usize, f64)],
) -> (Vec<f64>, Vec<f64>) {
    let mut tones = Tones::new(y, argvals);
    for &(bin, bin_period) in bins.iter().take(MAX_REFINED) {
        let new = Cycles {
            bin,
            shift: 0.0,
            bin_period,
        };
        tones.detected.push(DetectedPeriod {
            period: bin_period,
            confidence: 0.0,
            strength: 0.0,
            amplitude: 0.0,
            phase: 0.0,
            iteration: 0,
        });
        if tones.is_exhausted() {
            continue;
        }
        let wave = tones.fit_wave(new);
        if matches!(wave, Wave::Alternating { .. }) {
            let last = tones.detected.len() - 1;
            tones.detected[last].period = tones.shortest_period();
        }
        tones.remove(new, wave);
    }
    let refined = tones.detected.iter().map(|d| d.period);
    let others = bins.iter().skip(MAX_REFINED).map(|b| b.1);
    (refined.chain(others).collect(), tones.rest)
}

/// Removes one sinusoid after the other from a series.
pub(super) struct Tones<'a> {
    argvals: &'a [f64],
    /// Length of the series in time, one step more than the distance of its ends.
    span: f64,
    size: f64,
    /// The series without the sinusoids that no longer change.
    base: Vec<f64>,
    /// What is left of the series.
    rest: Vec<f64>,
    /// The sinusoids that are fitted jointly to `base`: the last ones of `detected`.
    cycles: Vec<Cycles>,
    detected: Vec<DetectedPeriod>,
}

impl<'a> Tones<'a> {
    pub(super) fn new(y: Vec<f64>, argvals: &'a [f64]) -> Self {
        let m = y.len();
        let step = (argvals[m - 1] - argvals[0]) / (m - 1) as f64;
        Self {
            argvals,
            span: step * m as f64,
            size: y.iter().map(|v| v * v).sum(),
            base: y.clone(),
            rest: y,
            cycles: Vec::new(),
            detected: Vec::new(),
        }
    }

    pub(super) fn into_detected(self) -> Vec<DetectedPeriod> {
        self.detected
    }

    /// Whether only rounding errors are left.
    fn is_exhausted(&self) -> bool {
        sum_of_squares(&self.rest) <= 1e-20 * self.size
    }

    /// Finds and removes the next sinusoid. `false` if there is none.
    pub(super) fn next(&mut self, min_confidence: f64, min_strength: f64) -> bool {
        if self.is_exhausted() {
            return false;
        }
        let m = self.rest.len();
        let rest = FdMatrix::from_slice(&self.rest, 1, m)
            .expect("dimension invariant: data.len() == n * m");
        let est = estimate_period_fft(&rest, self.argvals);
        if est.confidence < min_confidence || est.period.is_nan() || est.period.is_infinite() {
            return false;
        }
        let bin = (est.frequency * self.span).round() as usize;

        let new = Cycles {
            bin,
            shift: 0.0,
            bin_period: est.period,
        };
        let wave = self.fit_wave(new);
        // The period, and the series without the other sinusoids
        let (period, single) = match &wave {
            Wave::Joint(fit) => fit.last_alone(self.argvals, self.span),
            Wave::OnBin => (est.period, rest),
            Wave::Alternating { .. } => (self.shortest_period(), rest),
        };
        let strength = seasonal_strength_variance(&single, self.argvals, period, 3);
        if strength < min_strength || strength.is_nan() {
            return false;
        }

        self.detected.push(DetectedPeriod {
            period,
            confidence: est.confidence,
            strength,
            amplitude: 0.0,
            phase: 0.0,
            iteration: self.detected.len() + 1,
        });
        self.remove(new, wave);
        true
    }

    /// Two steps of the grid.
    fn shortest_period(&self) -> f64 {
        2.0 * self.span / self.rest.len() as f64
    }

    /// Best description of a new sinusoid near an FFT frequency.
    fn fit_wave(&mut self, new: Cycles) -> Wave {
        let joint = self.fit_with(new);
        if 2 * new.bin + 1 == self.rest.len() {
            let left = match &joint {
                Some(fit) if self.is_plausible(fit) => sum_of_squares(&fit.rest),
                Some(_) => f64::INFINITY,
                None => {
                    let mut rest = self.rest.clone();
                    fit_and_subtract_sinusoid(&mut rest, self.argvals, new.bin_period);
                    sum_of_squares(&rest)
                }
            };
            if let Some(wave) = self.alternating(left) {
                return wave;
            }
        }
        joint.map_or(Wave::OnBin, Wave::Joint)
    }

    /// Whether the last sinusoid of a fit is at most twice as large as the series it is fitted to.
    ///
    /// Next to the shortest period cosine and sine are nearly the same, so that a small difference of two
    /// huge waves can fit the noise.
    fn is_plausible(&self, fit: &JointFit) -> bool {
        let [a, b] = fit.waves[fit.waves.len() - 1];
        let mean = self.rest.iter().sum::<f64>() / self.rest.len() as f64;
        let largest = |a: f64, v: &f64| a.max((v - mean).abs());
        a.hypot(b) <= 2.0 * self.rest.iter().fold(0.0, largest)
    }

    /// The wave 1, -1, 1, ... in a series of odd length, if a sinusoid that leaves `left` is no better.
    ///
    /// It has half a cycle more than the largest FFT frequency. Cosine and sine are the same there, so that
    /// the fit of a sinusoid stops beside it.
    fn alternating(&self, left: f64) -> Option<Wave> {
        let m = self.rest.len() as f64;
        let sign = |j: usize| if j % 2 == 0 { 1.0 } else { -1.0 };
        let product = |(j, y): (usize, &f64)| (sign(j) - 1.0 / m) * y;
        let amplitude = self.rest.iter().enumerate().map(product).sum::<f64>() / (m - 1.0 / m);
        let without = |(j, y): (usize, &f64)| y - amplitude * sign(j);
        let rest: Vec<f64> = self.rest.iter().enumerate().map(without).collect();
        // The sinusoid has two more parameters. Noise makes it better by this much in 1 of 30 series.
        let limit = left * (1.0 + 7.0 / m) + 1e-20 * self.size;
        (sum_of_squares(&rest) <= limit).then_some(Wave::Alternating { amplitude, rest })
    }

    /// Removes the last sinusoid of `detected`.
    fn remove(&mut self, new: Cycles, wave: Wave) {
        match wave {
            Wave::Joint(fit) => self.accept(fit),
            Wave::OnBin => self.remove_on_bin(new),
            Wave::Alternating { amplitude, rest } => {
                self.rest = rest;
                self.start_group();
                let phase = 2.0 * PI * self.argvals[0] / self.shortest_period();
                let (sin, cos) = phase.sin_cos();
                let last = self.detected.len() - 1;
                self.detected[last].amplitude = amplitude.abs();
                self.detected[last].phase = (amplitude * sin).atan2(amplitude * cos);
            }
        }
    }

    /// Joint fit with a new sinusoid, or `None` if all of them have whole cycles.
    ///
    /// Starts a new group if the sinusoid cannot be fitted together with the ones before it.
    fn fit_with(&mut self, mut new: Cycles) -> Option<JointFit> {
        let m = self.rest.len();
        if 2 * new.bin == m {
            self.start_group();
            return None; // the shortest period, which has no phase
        }
        let near = |c: &Cycles| c.bin.abs_diff(new.bin) < 2;
        if self.cycles.len() >= MAX_JOINT || self.cycles.iter().any(near) {
            self.start_group();
        }
        new.shift = coarse_shift(&spectrum(&self.rest), new, m);
        let mut all = self.cycles.clone();
        all.push(new);
        let fit = self.fit_group(all);
        if fit.is_some() || self.cycles.iter().all(|c| c.shift == 0.0) {
            return fit;
        }
        self.start_group();
        self.fit_group(vec![new])
    }

    fn start_group(&mut self) {
        self.base.clone_from(&self.rest);
        self.cycles.clear();
    }

    /// `None` if all sinusoids stay on their FFT frequencies or the fit fails.
    fn fit_group(&self, mut cycles: Vec<Cycles>) -> Option<JointFit> {
        let m = self.base.len();
        if m <= 2 * (3 * cycles.len() + 1) {
            return None; // too few points for the parameters
        }
        let base = spectrum(&self.base);
        let mut free: Vec<usize> = (0..cycles.len()).collect();
        // Each round puts sinusoids on their FFT frequencies, so that there are at most len() + 1.
        loop {
            let shifts = Band::new(&base, &cycles, m).refine(&free)?;
            for (c, shift) in cycles.iter_mut().zip(shifts) {
                c.shift = shift;
            }
            let fit = self.fit_time(cycles.clone())?;
            let whole = Self::on_bin(&base, &fit, &free);
            if whole.is_empty() {
                return Some(fit);
            }
            free.retain(|i| !whole.contains(i));
            for &i in &whole {
                cycles[i].shift = 0.0;
            }
            if free.is_empty() {
                return None;
            }
        }
    }

    /// Amplitudes from the series itself.
    fn fit_time(&self, cycles: Vec<Cycles>) -> Option<JointFit> {
        let omegas: Vec<f64> = cycles
            .iter()
            .map(|c| 2.0 * PI * c.total() / self.span)
            .collect();
        let (waves, rest) = fit_waves(&self.base, self.argvals, &omegas)?;
        Some(JointFit {
            cycles,
            waves,
            rest,
        })
    }

    /// The sinusoids for which the data do not show a frequency beside that of the FFT.
    ///
    /// A shift counts if it exceeds four standard errors, and if it explains at least half of the
    /// coefficients next to the FFT frequency. Otherwise they come from something else, such as a
    /// trend.
    fn on_bin(base: &[Complex<f64>], fit: &JointFit, free: &[usize]) -> Vec<usize> {
        let m = fit.rest.len();
        let mut power: Vec<f64> = spectrum(&fit.rest)[1..]
            .iter()
            .map(Complex::norm_sqr)
            .collect();
        let middle = power.len() / 2;
        let median = *power.select_nth_unstable_by(middle, f64::total_cmp).1;
        // Noise of variance s^2 has a mean power of 4 s^2 / m, and a median of ln(2) times that. The
        // variance of a number of cycles is 6 s^2 / (pi^2 m amplitude^2).
        let variance = 1.5 * median / (std::f64::consts::LN_2 * PI * PI);

        let shifts: Vec<f64> = fit.cycles.iter().map(|c| c.shift).collect();
        let amplitudes = Band::new(base, &fit.cycles, m)
            .fit(&shifts)
            .map_or_else(Vec::new, |f| f.amplitudes);
        let on_bin = |i: usize| {
            let c = fit.cycles[i];
            let [a, b] = fit.waves[i];
            let error = (variance / (a * a + b * b)).sqrt();
            if c.shift.abs() <= (4.0 * error).max(1e-8) {
                return true;
            }
            let one = [c];
            let mut band = Band::new(base, &one, m);
            for (o, amplitude) in fit.cycles.iter().zip(amplitudes.chunks_exact(2)) {
                if o.bin != c.bin {
                    band.subtract(*o, amplitude);
                }
            }
            band.misfit(&[c.shift]) > 0.5 * band.misfit(&[0.0])
        };
        free.iter().copied().filter(|&i| on_bin(i)).collect()
    }

    /// Takes over a joint fit, which also changes the sinusoids before the new one.
    fn accept(&mut self, fit: JointFit) {
        let first = self.detected.len() - fit.cycles.len();
        for (i, (c, [a, b])) in fit.cycles.iter().zip(&fit.waves).enumerate() {
            let detected = &mut self.detected[first + i];
            detected.period = c.period(self.span);
            detected.amplitude = a.hypot(*b);
            detected.phase = b.atan2(*a);
        }
        self.cycles = fit.cycles;
        self.rest = fit.rest;
    }

    /// Removes the last detected sinusoid, which has whole cycles, on its own.
    fn remove_on_bin(&mut self, new: Cycles) {
        let before = self.rest.clone();
        let (_, _, mut amplitude, phase) =
            fit_and_subtract_sinusoid(&mut self.rest, self.argvals, new.bin_period);
        self.cycles.push(new);
        if 2 * new.bin == self.rest.len() {
            // This wave is only 1, -1, 1, ... and the projection finds twice its amplitude.
            amplitude *= 0.5;
            for (r, b) in self.rest.iter_mut().zip(before) {
                *r = 0.5 * (*r + b);
            }
            self.start_group();
        }
        let last = self.detected.len() - 1;
        self.detected[last].amplitude = amplitude;
        self.detected[last].phase = phase;
    }
}
