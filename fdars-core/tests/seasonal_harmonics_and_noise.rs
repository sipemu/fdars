//! Trends, the shortest period, periods between lags, and the false alarm probability (GH #166).

use fdars_core::seasonal::*;
use std::f64::consts::PI;

fn grid(m: usize, dt: f64) -> Vec<f64> {
    (0..m).map(|i| i as f64 * dt).collect()
}

fn sine(x: f64) -> f64 {
    (2.0 * PI * x).sin()
}

/// Reproducible Gaussian noise.
struct Noise(u64);

impl Noise {
    fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn gauss(&mut self) -> f64 {
        let radius = (-2.0 * self.uniform().max(1e-300).ln()).sqrt();
        radius * (2.0 * PI * self.uniform()).cos()
    }

    fn series(&mut self, m: usize) -> Vec<f64> {
        (0..m).map(|_| self.gauss()).collect()
    }
}

/// A trend raised the autocorrelation at half the period, so that the harmonic won.
#[test]
fn a_trend_does_not_turn_the_period_into_a_harmonic() {
    let m = 240;
    let t = grid(m, 0.5);
    for cycles in [6.5, 12.0, 20.0] {
        let p = 0.5 * m as f64 / cycles;
        let shape = |t: f64| 0.8 * sine(t / p) + sine(2.0 * t / p + 0.1);
        for slope in [0.0, 0.025, -0.05] {
            let y: Vec<f64> = t.iter().map(|&t| shape(t) + slope * t).collect();
            for found in [
                autoperiod(&y, &t, None, None).period,
                cfd_autoperiod(&y, &t, None, None).period,
            ] {
                let what = format!("{cycles} cycles, slope {slope}: {found} instead of {p}");
                assert!((found / p - 1.0).abs() < 0.02, "{what}");
            }
        }
    }
}

/// The last FFT frequency has one neighbour only and was never a candidate.
#[test]
fn autoperiod_and_cfd_find_the_shortest_period() {
    for m in [50, 61, 100, 201] {
        let t = grid(m, 0.1);
        for noise in [0.0, 0.5] {
            let e = Noise(m as u64).series(m);
            let sign = |j: usize| if j % 2 == 0 { 1.0 } else { -1.0 };
            let y: Vec<f64> = (0..m).map(|j| 3.0 + sign(j) + noise * e[j]).collect();
            for found in [
                autoperiod(&y, &t, None, None).period,
                cfd_autoperiod(&y, &t, None, None).period,
            ] {
                // within one cycle over the series
                let cycles = 0.1 * m as f64 * (1.0 / found - 5.0);
                assert!(cycles.abs() < 1.0, "{m}, noise {noise}: {found}");
            }
        }
    }
}

/// The ACF ends at half the length. Such periods are a documented limit.
#[test]
fn a_single_cycle_is_no_period() {
    let m = 100;
    let t = grid(m, 1.0);
    let y: Vec<f64> = t.iter().map(|t| sine(t / 100.0)).collect();
    let r = autoperiod(&y, &t, None, None);
    let cfd = cfd_autoperiod(&y, &t, None, None);
    // only rounding errors have a peak
    assert!(
        r.confidence < 1e-9 && cfd.confidence < 1e-9,
        "{r:?} {cfd:?}"
    );
    assert!(r.candidates.iter().all(|c| c.period < 60.0), "{r:?}");
}

#[test]
fn acf_refined_finds_periods_between_lags() {
    let m = 200;
    let t = grid(m, 0.5);
    for steps in [2.0, 2.5, 3.3, 4.4, 7.4, 12.0, 23.45] {
        let p = 0.5 * steps;
        let clean: Vec<f64> = t.iter().map(|t| sine(t / p + 0.1)).collect();
        for (noise, limit) in [(0.0, 0.003), (0.3, 0.01)] {
            let e = Noise(3).series(m);
            let y: Vec<f64> = clean.iter().zip(&e).map(|(y, e)| y + noise * e).collect();
            let est = estimate_period_acf_refined(&y, 1, m, &t, m / 2).unwrap();
            // The first peak within the tolerance of the prominence can be a multiple of 2.5 or 3.3 steps.
            let cycles = (est.period / p).round();
            assert!(cycles == 1.0 || steps < 4.0, "{steps}: {est:?}");
            let off = (est.period / cycles / p - 1.0).abs();
            assert!(off < limit, "{steps}, noise {noise}: {est:?}");
            assert_eq!(est.frequency, 1.0 / est.period);
            let whole = estimate_period_acf(&y, 1, m, &t, m / 2);
            assert_eq!((est.power, est.confidence), (whole.power, whole.confidence));
        }
    }
    // no peak
    let line = estimate_period_acf_refined(&t, 1, m, &t, m / 2).unwrap();
    assert!(line.period.is_nan() && line.confidence == 0.0);
    assert!(estimate_period_acf_refined(&t, 1, m, &t, 3).is_err());
    let y = vec![f64::NAN; m];
    assert!(estimate_period_acf_refined(&y, 1, m, &t, 50).is_err());
}

/// Shares of white noise series with a probability below 5 %: (exponential, Baluev).
fn alarms(n: usize, runs: u64, frequencies: Option<&[f64]>, factor: f64) -> (usize, usize) {
    let mut count = (0, 0);
    for run in 0..runs {
        let mut noise = Noise(77_000 + run);
        let mut t: Vec<f64> = (0..n).map(|_| n as f64 * noise.uniform()).collect();
        t.sort_by(f64::total_cmp);
        let y = noise.series(n);
        let r = lomb_scargle(&t, &y, frequencies, None, Some(factor));
        count.0 += usize::from(r.false_alarm_probability < 0.05);
        count.1 += usize::from(r.false_alarm_probability_baluev < 0.05);
    }
    count
}

/// 50 expected of 1000, standard error 7. The exponential distribution gives 0 to 12 for so few values.
#[test]
fn baluev_probability_is_right_for_few_values() {
    for n in [15, 30] {
        let (_, found) = alarms(n, 1000, None, 1.0);
        assert!((15..=71).contains(&found), "{n} values: {found}");
    }
}

/// 200 frequencies within a tenth of the range were counted as 100 independent ones.
#[test]
fn a_narrow_range_of_frequencies_is_not_counted_as_the_whole() {
    let narrow: Vec<f64> = (0..200)
        .map(|k| 0.2 + 0.03 * f64::from(k) / 199.0)
        .collect();
    let (exponential, baluev) = alarms(100, 1000, Some(&narrow), 1.0);
    assert!((15..=71).contains(&exponential), "{exponential}"); // 1 before
    assert!((29..=71).contains(&baluev), "{baluev}");
}

/// The formula of Baluev (2008) with its gamma functions written out for n = 5.
#[test]
fn baluev_probability_matches_the_formula() {
    let t = [0.0, 1.3, 2.1, 3.7, 4.4];
    let y = [1.0, -0.5, 0.8, -1.1, 0.3];
    // so many frequencies that the sum over them is no limit
    let r = lomb_scargle(&t, &y, None, Some(100.0), None);
    let share = r.peak_power / 2.0;
    let mean = 2.3;
    let variance = t.iter().map(|t| (t - mean) * (t - mean)).sum::<f64>() / 5.0;
    let range = r.frequencies[r.frequencies.len() - 1] - r.frequencies[0];
    // gamma(2) / gamma(3 / 2) = 2 / sqrt(pi)
    let gamma = 0.5f64.sqrt() * 2.0 / PI.sqrt();
    let peaks =
        gamma * range * (4.0 * PI * variance).sqrt() * (1.0 - share).sqrt() * (2.0 * share).sqrt();
    let expected = 1.0 - share * (-peaks).exp(); // (1 - share)^((n - 3) / 2) at one frequency
    assert!((r.false_alarm_probability_baluev - expected).abs() < 1e-12);
}

#[test]
fn baluev_probability_of_unusable_and_constant_data() {
    let t = grid(20, 1.0);
    let bad = lomb_scargle(&t, &[f64::NAN; 20], None, None, None);
    assert!(bad.false_alarm_probability_baluev.is_nan());
    let constant = lomb_scargle(&t, &[2.0; 20], None, None, None);
    assert_eq!(constant.false_alarm_probability_baluev, 1.0);
    let wave: Vec<f64> = t.iter().map(|t| sine(t / 5.0)).collect();
    let found = lomb_scargle(&t, &wave, None, None, None).false_alarm_probability_baluev;
    assert!((0.0..1e-12).contains(&found), "{found}");
    let three = lomb_scargle(&t[..3], &wave[..3], None, None, None);
    assert!((0.0..=1.0).contains(&three.false_alarm_probability_baluev));
}
