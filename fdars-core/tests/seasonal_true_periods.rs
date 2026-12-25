//! Period detectors return the period, not an FFT frequency, a short lag, a multiple or a part (GH #157).

use fdars_core::matrix::FdMatrix;
use fdars_core::seasonal::*;
use std::f64::consts::PI;

fn grid(m: usize, dt: f64) -> Vec<f64> {
    (0..m).map(|i| i as f64 * dt).collect()
}

fn series(m: usize, f: impl Fn(f64) -> f64) -> Vec<f64> {
    (0..m).map(|i| f(i as f64)).collect()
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

    fn add(&mut self, y: &[f64], scale: f64) -> Vec<f64> {
        y.iter().map(|v| v + scale * self.gauss()).collect()
    }
}

fn assert_near(found: f64, period: f64, relative: f64, what: &str) {
    assert!(
        (found / period - 1.0).abs() < relative,
        "{what}: expected {period}, got {found}"
    );
}

/// Periods with 2.5 cycles were 25 % off, with 5.5 cycles 9 %.
#[test]
fn autoperiod_and_cfd_find_periods_between_fft_frequencies() {
    let m = 200;
    let t = grid(m, 1.0);
    for cycles in [2.5, 3.6, 5.5, 7.4, 12.5] {
        let p = m as f64 / cycles;
        for (what, y) in [
            ("sine", series(m, |x| sine(x / p + 0.1))),
            (
                "two harmonics, trend",
                series(m, |x| {
                    sine(x / p) + 0.4 * sine(2.0 * x / p + 0.1) + 0.01 * x
                }),
            ),
        ] {
            let what = format!("{what}, {cycles} cycles");
            assert_near(autoperiod(&y, &t, None, None).period, p, 0.02, &what);
            assert_near(cfd_autoperiod(&y, &t, None, None).period, p, 0.02, &what);
        }
    }
}

/// Series with whole cycles keep their period, with the same bits.
#[test]
fn periods_on_an_fft_frequency_stay() {
    let m = 200;
    let t = grid(m, 1.0);
    let fft = 1.0 / (10.0 / 200.0);
    let y = series(m, |x| sine(x / 20.0 + 0.1));
    let noisy = Noise(5).add(&y, 0.5);
    for y in [y, noisy] {
        let data = FdMatrix::from_column_major(y.clone(), 1, m).unwrap();
        let refined = estimate_period_fft_refined(&data, &t).unwrap();
        for found in [
            estimate_period_fft(&data, &t).period,
            refined.period,
            autoperiod(&y, &t, None, None).period,
        ] {
            assert_eq!(found.to_bits(), f64::to_bits(fft), "{found}");
        }
        // a weighted mean of one value
        assert_near(
            cfd_autoperiod(&y, &t, None, None).period,
            20.0,
            1e-15,
            "cfd",
        );
    }
}

#[test]
fn the_fft_estimate_stays_and_the_refined_one_finds_the_period() {
    let m = 201;
    let t = grid(m, 0.1);
    for cycles in [1.3, 2.5, 5.5, 20.4, 60.5] {
        let p = 0.1 * m as f64 / cycles;
        let y = t.iter().map(|t| 3.0 + sine(t / p + 0.2)).collect();
        let data = FdMatrix::from_column_major(y, 1, m).unwrap();
        let bin = estimate_period_fft(&data, &t);
        let whole = 0.1 * m as f64 / bin.period;
        assert!((whole - whole.round()).abs() < 1e-9, "{whole} cycles");
        let refined = estimate_period_fft_refined(&data, &t).unwrap();
        assert_near(refined.period, p, 0.02, &format!("{cycles} cycles"));
        assert_eq!(refined.frequency, 1.0 / refined.period);
        assert_eq!(
            (refined.power, refined.confidence),
            (bin.power, bin.confidence)
        );
    }
    // the shortest period, in a series of odd length
    let y = series(m, |x| 1.0 - 2.0 * (x % 2.0));
    let data = FdMatrix::from_column_major(y, 1, m).unwrap();
    let refined = estimate_period_fft_refined(&data, &t).unwrap();
    assert_near(refined.period, 0.2, 1e-12, "alternating");

    let short = FdMatrix::zeros(1, 3);
    assert!(estimate_period_fft_refined(&short, &[0.0, 1.0, 2.0]).is_err());
}

/// With noise the first local maximum was at lag 2 or 3.
#[test]
fn acf_passes_over_peaks_of_noise_and_smaller_humps() {
    let m = 300;
    let t = grid(m, 0.5);
    let acf = |y: &[f64]| estimate_period_acf(y, 1, m, &t, m / 2).period;
    for seed in 0..20 {
        for p in [7.0, 25.0, 60.0] {
            let y = Noise(seed).add(&series(m, |x| sine(x / p)), 0.6);
            assert!((acf(&y) - 0.5 * p).abs() <= 1.5, "{seed}, {p}: {}", acf(&y));
        }
    }
    // two humps per period
    let y = series(m, |x| 0.8 * sine(x / 40.0) + sine(x / 20.0 + 0.1));
    assert_eq!(acf(&y), 20.0);
    // the first peak of 1, -1, 1, ... is at lag 2, not 4
    assert_eq!(acf(&series(m, |x| 1.0 - 2.0 * (x % 2.0))), 1.0);
    // a trend has no peak
    assert!(acf(&t).is_nan());
}

#[test]
fn sazed_finds_periods_in_noise_and_between_fft_frequencies() {
    let m = 300;
    let t = grid(m, 1.0);
    for seed in 0..20 {
        for cycles in [5.5, 12.4, 30.0] {
            let p = m as f64 / cycles;
            let y = Noise(seed).add(&series(m, |x| sine(x / p)), 0.6);
            let r = sazed(&y, &t, None);
            assert_near(r.period, p, 0.05, &format!("seed {seed}: {r:?}"));
            assert!(r.agreeing_components >= 3, "{r:?}");
        }
    }
}

/// With a trend the autocorrelation is large at every lag, also for noise.
#[test]
fn sazed_reports_no_period_for_a_trend_with_noise() {
    let m = 200;
    let t = grid(m, 1.0);
    let found = (0..50)
        .filter(|&seed| {
            let y = Noise(seed).add(&series(m, |x| 0.015 * x), 1.0);
            sazed(&y, &t, None).period.is_finite()
        })
        .count();
    assert!(found <= 7, "{found} of 50"); // 26 before
}

/// Periods from about 20 points were reported as 2, and the oscillation as the trend.
#[test]
fn ssa_finds_long_periods_and_keeps_them_out_of_the_trend() {
    let m = 400;
    for p in [12.0, 20.0, 24.0, 33.3, 40.0, 60.0, 80.0] {
        let line = series(m, |x| 5.0 + 0.004 * x);
        let wave = series(m, |x| sine(x / p + 0.1));
        let y: Vec<f64> = line.iter().zip(&wave).map(|(a, b)| a + b).collect();
        for (sigma, y) in [(0.0, y.clone()), (0.3, Noise(3).add(&y, 0.3))] {
            let r = ssa(&y, None, None, None, None);
            assert_near(r.detected_period, p, 0.05, &format!("sigma {sigma}"));
            let off = |a: &[f64], b: &[f64]| {
                let sum: f64 = a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum();
                (sum / m as f64).sqrt()
            };
            assert!(off(&r.trend, &line) < 0.2, "{p}: {}", off(&r.trend, &line));
            let off = off(&r.seasonal, &wave);
            assert!(off < 0.3, "{p}, sigma {sigma}: {off}");
        }
    }
}

#[test]
fn ssa_of_a_trend_counts_no_component_twice() {
    let y = series(100, |x| 2.0 + 0.1 * x);
    let r = ssa(&y, None, None, None, None);
    for ((trend, seasonal), y) in r.trend.iter().zip(&r.seasonal).zip(&y) {
        assert!((trend - y).abs() < 1e-8 && seasonal.abs() < 1e-8);
    }
}

/// The default window excludes neighbours closer than 1/8 of the length.
#[test]
fn matrix_profile_finds_periods_inside_the_exclusion_zone() {
    let m = 400;
    for p in [5.0, 8.0, 12.0, 12.5, 20.0, 33.0, 70.0] {
        let y = series(m, |x| {
            sine(x / p) + 0.5 * sine(2.0 * x / p + 0.1) + 0.01 * x
        });
        for y in [y.clone(), Noise(1).add(&y, 0.2)] {
            let r = matrix_profile(&y, None, None);
            assert_near(r.primary_period, p, 0.03, &format!("{r:?}"));
            assert_eq!(r.detected_periods[0], r.primary_period);
            assert!(r.confidence > 0.2 && r.confidence <= 1.0, "{p}: {r:?}");
        }
    }
}

/// Two humps per period: the distance of the neighbours is the period, not half of it.
#[test]
fn matrix_profile_keeps_a_period_with_two_humps() {
    let y = series(200, |x| 0.7 * sine(x / 80.0) + sine(x / 40.0 + 0.2));
    let r = matrix_profile(&y, None, None);
    assert_near(r.primary_period, 80.0, 0.02, "two humps");
}

/// Half a cycle beside the largest FFT frequency; the amplitude was wrong and the rest came back.
#[test]
fn an_alternating_series_of_odd_length_has_one_period() {
    let m = 101;
    let t: Vec<f64> = (0..m).map(|i| 0.3 + 0.1 * i as f64).collect();
    let clean = series(m, |x| 2.0 + 1.5 * (1.0 - 2.0 * (x % 2.0)));
    let d = detect_multiple_periods(&clean, 1, m, &t, 5, 0.4, 0.15);
    assert_eq!(d.len(), 1, "{d:?}");
    assert_near(d[0].period, 0.2, 1e-12, "period");
    let wave = |t: f64| d[0].amplitude * (2.0 * PI * t / d[0].period - d[0].phase).cos();
    for (t, y) in t.iter().zip(&clean) {
        assert!((wave(*t) + 2.0 - y).abs() < 1e-9);
    }

    for seed in 0..40 {
        let y = Noise(seed).add(&clean, 0.3);
        let d = detect_multiple_periods(&y, 1, m, &t, 5, 0.4, 0.15);
        assert_near(d[0].period, 0.2, 0.004, "with noise");
        // the standard error is 0.03
        assert_near(d[0].amplitude, 1.5, 0.1, &format!("seed {seed}"));
    }
}

/// White noise at random times: the share of false alarms was about 17 % for a nominal 5 %.
#[test]
fn false_alarm_probability_counts_the_frequencies_above_nyquist() {
    let (n, runs) = (100, 200);
    let mut alarms = 0;
    for run in 0..runs {
        let mut noise = Noise(1000 + run);
        let mut t: Vec<f64> = (0..n).map(|_| 100.0 * noise.uniform()).collect();
        t.sort_by(f64::total_cmp);
        let y: Vec<f64> = (0..n).map(|_| noise.gauss()).collect();
        let r = lomb_scargle(&t, &y, None, None, Some(5.0));
        alarms += usize::from(r.false_alarm_probability < 0.05);
    }
    assert!(alarms <= 18, "{alarms} of {runs}"); // 10 expected, standard error 3
}

/// Up to the pseudo-Nyquist frequency, and on a grid of times for any range, the count is `n`.
#[test]
fn false_alarm_probability_stays_where_it_was_right() {
    let n = 60;
    let expected = |r: &LombScargleResult| 1.0 - (1.0 - (-r.peak_power).exp()).powi(n);
    let mut noise = Noise(8);
    let y: Vec<f64> = (0..n).map(|_| noise.gauss()).collect();
    let even: Vec<f64> = (0..n).map(|i| 0.1 * f64::from(i)).collect();
    let random: Vec<f64> = (0..n)
        .map(|i| f64::from(i) + 0.9 * noise.uniform())
        .collect();
    for (t, factor) in [(&even, 1.0), (&even, 5.0), (&random, 1.0)] {
        let r = lomb_scargle(t, &y, None, None, Some(factor));
        assert!((r.false_alarm_probability - expected(&r)).abs() < 1e-12);
    }
}
