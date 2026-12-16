use super::*;
use rand::rngs::StdRng;
use rand::SeedableRng;
use rand_distr::{Distribution, Normal};

const M: usize = 100;
const NOISE_SD: f64 = 0.2;

fn grid(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1) as f64).collect()
}

/// Smooth curves with 4 principal modes plus white measurement noise.
/// Returns row-major curves so dips can be injected before packing.
fn simulate_curves(n: usize, m: usize, rng: &mut StdRng) -> Vec<Vec<f64>> {
    let t = grid(m);
    let sds = [1.0_f64, 0.7, 0.5, 0.3];
    let std = Normal::new(0.0, 1.0).unwrap();
    (0..n)
        .map(|_| {
            let xi: Vec<f64> = sds.iter().map(|s| s * std.sample(rng)).collect();
            t.iter()
                .map(|&tt| {
                    let mut v = (2.0 * std::f64::consts::PI * tt).sin();
                    for (k, x) in xi.iter().enumerate() {
                        v += x
                            * std::f64::consts::SQRT_2
                            * ((k as f64 + 1.0) * std::f64::consts::PI * tt).sin();
                    }
                    v + NOISE_SD * std.sample(rng)
                })
                .collect()
        })
        .collect()
}

fn pack(curves: &[Vec<f64>]) -> FdMatrix {
    let n = curves.len();
    let m = curves[0].len();
    let mut vals = vec![0.0; n * m];
    for (i, c) in curves.iter().enumerate() {
        for (j, &v) in c.iter().enumerate() {
            vals[i + j * n] = v;
        }
    }
    FdMatrix::from_column_major(vals, n, m).unwrap()
}

fn spm_cfg(seed: u64) -> SpmConfig {
    SpmConfig {
        ncomp: 4,
        seed,
        ..SpmConfig::default()
    }
}

fn phase1_chart(seed: u64, local: &LocalResidualConfig) -> LocalResidualChart {
    let mut rng = StdRng::seed_from_u64(seed);
    let data = pack(&simulate_curves(300, M, &mut rng));
    spm_local_phase1(&data, &grid(M), &spm_cfg(seed), local).unwrap()
}

/// Inject a dip of depth `depth` over `width` grid points at a random location;
/// returns the injected window `[start, start + width)`.
fn inject_dip(curve: &mut [f64], depth: f64, width: usize, rng: &mut StdRng) -> usize {
    use rand::Rng;
    let start = rng.gen_range(5..(curve.len() - 5 - width));
    for v in &mut curve[start..start + width] {
        *v -= depth;
    }
    start
}

// ── Hand-computed / invariant checks ─────────────────────────────────────

#[test]
fn scan_width_hand_computed() {
    let z = [0.0, 1.0, -3.0, -2.0, 0.5, 0.0];
    // width-2 window sums: 1, -2, -5, -1.5, 0.5
    let (s, st) = scan_width(&z, 2, ScanDirection::TwoSided);
    assert!((s - 5.0 / 2f64.sqrt()).abs() < 1e-15);
    assert_eq!(st, 2);
    let (s, st) = scan_width(&z, 2, ScanDirection::Lower);
    assert!((s - 5.0 / 2f64.sqrt()).abs() < 1e-15);
    assert_eq!(st, 2);
    let (s, st) = scan_width(&z, 2, ScanDirection::Upper);
    assert!((s - 1.0 / 2f64.sqrt()).abs() < 1e-15);
    assert_eq!(st, 0);
    let (s, st) = scan_width(&z, 1, ScanDirection::TwoSided);
    assert_eq!((s, st), (3.0, 2));
    // full width: |sum| / sqrt(6)
    let (s, st) = scan_width(&z, 6, ScanDirection::TwoSided);
    assert!((s - 3.5 / 6f64.sqrt()).abs() < 1e-15);
    assert_eq!(st, 0);
}

#[test]
fn loo_downdate_matches_direct() {
    let mut rng = StdRng::seed_from_u64(3);
    let std = Normal::new(0.3, 2.0).unwrap();
    let n = 17;
    let vals: Vec<f64> = (0..n).map(|_| std.sample(&mut rng)).collect();
    let res = FdMatrix::from_column_major(vals.clone(), n, 1).unwrap();
    let (mean, ss) = pointwise_moments(&res);
    for i in 0..n {
        let others: Vec<f64> = (0..n).filter(|&k| k != i).map(|k| vals[k]).collect();
        let mu = others.iter().sum::<f64>() / (n - 1) as f64;
        let sd = (others.iter().map(|v| (v - mu).powi(2)).sum::<f64>() / (n - 2) as f64).sqrt();
        let (mu_l, sd_l) = loo_mean_sd(mean[0], ss[0], vals[i], n, 0.0);
        assert!((mu - mu_l).abs() < 1e-12, "mean {mu} vs {mu_l}");
        assert!((sd - sd_l).abs() < 1e-12, "sd {sd} vs {sd_l}");
    }
}

#[test]
fn combine_widths_hand_computed() {
    // u = ((2.5 − 2)/0.5, (35 − 20)/10) = (1.0, 1.5) → T = 1.5 at width index 1.
    let (t, w) = combine_widths(&[(2.5, 0), (35.0, 0)], &[2.0, 20.0], &[0.5, 10.0]);
    assert_eq!((t, w), (1.5, 1));
    let (t, w) = combine_widths(&[(4.0, 0), (35.0, 0)], &[2.0, 20.0], &[0.5, 10.0]);
    assert_eq!((t, w), (4.0, 0));
}

#[test]
fn calibrate_scan_matches_direct_loo() {
    let mut rng = StdRng::seed_from_u64(8);
    let std = Normal::new(3.0, 0.7).unwrap();
    let (n, nw) = (12, 3);
    let vals: Vec<f64> = (0..n * nw).map(|_| std.sample(&mut rng)).collect();
    let mat = FdMatrix::from_column_major(vals, n, nw).unwrap();
    let (mean, sd, combined) = calibrate_scan(&mat);
    for w in 0..nw {
        let col = mat.column(w);
        let mu = col.iter().sum::<f64>() / n as f64;
        let s = (col.iter().map(|v| (v - mu).powi(2)).sum::<f64>() / (n - 1) as f64).sqrt();
        assert!((mean[w] - mu).abs() < 1e-12 && (sd[w] - s).abs() < 1e-12);
    }
    for i in 0..n {
        let mut best = f64::NEG_INFINITY;
        for w in 0..nw {
            let others: Vec<f64> = (0..n).filter(|&k| k != i).map(|k| mat[(k, w)]).collect();
            let mu = others.iter().sum::<f64>() / (n - 1) as f64;
            let s = (others.iter().map(|v| (v - mu).powi(2)).sum::<f64>() / (n - 2) as f64).sqrt();
            best = best.max((mat[(i, w)] - mu) / s);
        }
        assert!(
            (combined[i] - best).abs() < 1e-10,
            "{} vs {best}",
            combined[i]
        );
    }
}

#[test]
fn widths_resolution() {
    assert_eq!(resolve_widths(&[], 100).unwrap(), vec![1, 2, 4, 8, 16]);
    assert_eq!(resolve_widths(&[], 3).unwrap(), vec![1]);
    assert_eq!(resolve_widths(&[4, 1, 4], 10).unwrap(), vec![1, 4]);
}

// ── Existing outputs unchanged ───────────────────────────────────────────

#[test]
fn spe_t2_bit_identical() {
    let mut rng = StdRng::seed_from_u64(11);
    let data = pack(&simulate_curves(120, M, &mut rng));
    let new = pack(&simulate_curves(30, M, &mut rng));
    let argvals = grid(M);
    let cfg = spm_cfg(5);
    let chart = spm_local_phase1(&data, &argvals, &cfg, &LocalResidualConfig::default()).unwrap();
    let base = spm_phase1(&data, &argvals, &cfg).unwrap();
    assert_eq!(chart.spm, base);
    let res = spm_local_monitor(&chart, &new, &argvals).unwrap();
    let base_mon = spm_monitor(&base, &new, &argvals).unwrap();
    assert_eq!(res.spm, base_mon);
    for (a, b) in res.spm.spe.iter().zip(&base_mon.spe) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    for (a, b) in res.spm.t2.iter().zip(&base_mon.t2) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    // Output shapes
    assert_eq!(res.sup_stat.len(), 30);
    assert_eq!(res.scan_by_width.shape(), (30, chart.widths.len()));
    assert_eq!(res.standardized_residuals.shape(), (30, M));
    assert_eq!(chart.sup_phase1.len(), chart.spm.spe_phase1.len());
}

// ── Localisation ─────────────────────────────────────────────────────────

#[test]
fn large_dip_detected_and_localised() {
    for direction in [ScanDirection::TwoSided, ScanDirection::Lower] {
        let local = LocalResidualConfig {
            direction,
            ..LocalResidualConfig::default()
        };
        let chart = phase1_chart(21, &local);
        let mut rng = StdRng::seed_from_u64(99);
        let mut curves = simulate_curves(50, M, &mut rng);
        let starts: Vec<usize> = curves
            .iter_mut()
            .map(|c| inject_dip(c, 10.0 * NOISE_SD, 4, &mut rng))
            .collect();
        let res = spm_local_monitor(&chart, &pack(&curves), &grid(M)).unwrap();
        for (i, &s) in starts.iter().enumerate() {
            let e = s + 3;
            assert!(res.scan_alarm[i], "curve {i}: no scan alarm");
            assert!(res.sup_alarm[i], "curve {i}: no sup alarm");
            assert!(
                (s..=e).contains(&res.sup_argmax[i]),
                "curve {i}: sup argmax {} outside [{s}, {e}]",
                res.sup_argmax[i]
            );
            assert!(
                res.scan_start[i] <= e && res.scan_end[i] >= s,
                "curve {i}: window [{}, {}] misses [{s}, {e}]",
                res.scan_start[i],
                res.scan_end[i]
            );
        }
    }
}

// ── Power vs SPE at equal false-alarm rate ───────────────────────────────

#[derive(Default)]
struct PowerCounts {
    n: usize,
    scan: usize,
    sup: usize,
    spe: usize,
    clean_scan: usize,
    clean_sup: usize,
    clean_spe: usize,
    spe_matched: usize,
    scan_off_dip: usize,
}

/// One Phase I chart: alarms on `n_sim` dipped and `n_sim` clean curves.
/// SPE is judged at the same conformal order statistic of its (out-of-sample)
/// calibration values, i.e. at the same nominal false-alarm rate.
fn power_one_chart(seed: u64, n_sim: usize, width: usize, acc: &mut PowerCounts) {
    let local = LocalResidualConfig::default();
    let chart = phase1_chart(seed, &local);
    let k = conformal_rank(chart.spm.spe_phase1.len(), local.alpha).unwrap();
    let spe_limit = conformal_limit(&chart.spm.spe_phase1, k);
    let mut rng = StdRng::seed_from_u64(seed + 7_000);
    let clean = simulate_curves(n_sim, M, &mut rng);
    let mut dipped = simulate_curves(n_sim, M, &mut rng);
    let starts: Vec<usize> = dipped
        .iter_mut()
        .map(|c| inject_dip(c, 2.0 * NOISE_SD, width, &mut rng))
        .collect();
    let argvals = grid(M);
    let rc = spm_local_monitor(&chart, &pack(&clean), &argvals).unwrap();
    let rd = spm_local_monitor(&chart, &pack(&dipped), &argvals).unwrap();
    let cnt = |v: &[bool]| v.iter().filter(|&&a| a).count();
    let spe_cnt =
        |r: &LocalResidualMonitorResult| r.spm.spe.iter().filter(|&&s| s > spe_limit).count();
    acc.n += n_sim;
    acc.scan += cnt(&rd.scan_alarm);
    acc.sup += cnt(&rd.sup_alarm);
    acc.spe += spe_cnt(&rd);
    acc.clean_scan += cnt(&rc.scan_alarm);
    acc.clean_sup += cnt(&rc.sup_alarm);
    acc.clean_spe += spe_cnt(&rc);
    // Size-matched SPE: limit chosen on the clean curves so that SPE has exactly
    // the scan chart's realised clean false-alarm count for this chart.
    let mut clean_spe = rc.spm.spe.clone();
    clean_spe.sort_by(|a, b| b.total_cmp(a));
    let matched_limit = clean_spe[cnt(&rc.scan_alarm)];
    acc.spe_matched += rd.spm.spe.iter().filter(|&&s| s > matched_limit).count();
    acc.scan_off_dip += (0..n_sim)
        .filter(|&i| {
            rd.scan_alarm[i]
                && !(rd.scan_start[i] < starts[i] + width && rd.scan_end[i] >= starts[i])
        })
        .count();
}

#[test]
fn scan_more_powerful_than_spe_on_short_dips() {
    // Pooled over several Phase I charts so that the conditional false-alarm
    // rates (random given one calibration set) average to the nominal rate for
    // every chart type; realised clean false-alarm rates are reported.
    let width = 5;
    let mut acc = PowerCounts::default();
    for r in 0..8 {
        power_one_chart(300 + r, 300, width, &mut acc);
    }
    let nf = acc.n as f64;
    let rate = |c: usize| c as f64 / nf;
    let (p_scan, p_sup, p_spe) = (rate(acc.scan), rate(acc.sup), rate(acc.spe));
    let (fa_scan, fa_sup, fa_spe) = (
        rate(acc.clean_scan),
        rate(acc.clean_sup),
        rate(acc.clean_spe),
    );
    let off = rate(acc.scan_off_dip);
    println!(
        "dip depth 2σ width {width} ({} curves): power scan {p_scan:.3}, sup {p_sup:.3}, SPE {p_spe:.3}; \
         clean FA scan {fa_scan:.4}, sup {fa_sup:.4}, SPE {fa_spe:.4}; scan alarms off the dip {off:.4}",
        acc.n
    );
    let se = (p_scan * (1.0 - p_scan) / nf + p_spe * (1.0 - p_spe) / nf).sqrt();
    assert!(
        p_scan - p_spe > 4.0 * se,
        "scan power {p_scan} not significantly above SPE power {p_spe} (se {se})"
    );
    // SPE at exactly the scan chart's realised false-alarm rate (per chart).
    let p_spe_m = rate(acc.spe_matched);
    println!("SPE power at the scan chart's realised false-alarm rate: {p_spe_m:.3}");
    let se_m = (p_scan * (1.0 - p_scan) / nf + p_spe_m * (1.0 - p_spe_m) / nf).sqrt();
    assert!(
        p_scan - p_spe_m > 4.0 * se_m,
        "scan power {p_scan} not significantly above size-matched SPE power {p_spe_m} (se {se_m})"
    );
    // Localisation: a scan alarm whose window misses the dip can only be caused
    // by noise elsewhere, so its rate must not exceed the clean false-alarm rate
    // (4σ tolerance on the difference of the two binomial rates).
    let se_off = ((off * (1.0 - off) + fa_scan * (1.0 - fa_scan)) / nf).sqrt();
    assert!(
        off <= fa_scan + 4.0 * se_off,
        "off-dip scan alarm rate {off} exceeds clean FA {fa_scan} (se {se_off})"
    );
}

// ── False-alarm rate on clean Phase II curves ────────────────────────────

#[test]
fn false_alarm_rate_near_nominal() {
    let local = LocalResidualConfig::default();
    let reps = 20;
    let n_new = 500;
    let argvals = grid(M);
    let (mut a_scan, mut a_sup, mut total) = (0usize, 0usize, 0usize);
    let mut nominal = 0.0;
    let mut n_cal = 0;
    for r in 0..reps {
        let chart = phase1_chart(1000 + r as u64, &local);
        nominal = chart.false_alarm_rate;
        n_cal = chart.sup_phase1.len();
        let mut rng = StdRng::seed_from_u64(5000 + r as u64);
        let res = spm_local_monitor(
            &chart,
            &pack(&simulate_curves(n_new, M, &mut rng)),
            &argvals,
        )
        .unwrap();
        a_scan += res.scan_alarm.iter().filter(|&&a| a).count();
        a_sup += res.sup_alarm.iter().filter(|&&a| a).count();
        total += n_new;
    }
    let fa_scan = a_scan as f64 / total as f64;
    let fa_sup = a_sup as f64 / total as f64;
    // Variance of the pooled estimate: Monte Carlo (binomial) part plus the
    // randomness of the conditional false-alarm rate given each calibration
    // set (≈ Beta, variance α(1−α)/(n_cal+2)), averaged over `reps` charts.
    let a = nominal;
    let var = a * (1.0 - a) / total as f64 + a * (1.0 - a) / ((n_cal as f64 + 2.0) * reps as f64);
    let bound = 4.0 * var.sqrt();
    println!(
        "clean FA: scan {fa_scan:.4}, sup {fa_sup:.4}; nominal {a:.4} (n_cal {n_cal}), 4σ bound {bound:.4}"
    );
    assert!(
        (fa_scan - a).abs() <= bound,
        "scan FA {fa_scan} vs {a} ± {bound}"
    );
    assert!(
        (fa_sup - a).abs() <= bound,
        "sup FA {fa_sup} vs {a} ± {bound}"
    );
}

// ── Errors ───────────────────────────────────────────────────────────────

#[test]
fn errors() {
    let mut rng = StdRng::seed_from_u64(1);
    let curves = simulate_curves(80, 30, &mut rng);
    let data = pack(&curves);
    let argvals = grid(30);
    let cfg = spm_cfg(1);
    let local = LocalResidualConfig::default();

    let mut bad = curves.clone();
    bad[3][7] = f64::NAN;
    assert!(matches!(
        spm_local_phase1(&pack(&bad), &argvals, &cfg, &local),
        Err(FdarError::InvalidParameter {
            parameter: "data",
            ..
        })
    ));
    assert!(matches!(
        spm_local_phase1(&data, &grid(29), &cfg, &local),
        Err(FdarError::InvalidDimension { .. })
    ));
    for w in [0usize, 31] {
        let l = LocalResidualConfig {
            widths: vec![2, w],
            ..LocalResidualConfig::default()
        };
        assert!(matches!(
            spm_local_phase1(&data, &argvals, &cfg, &l),
            Err(FdarError::InvalidParameter {
                parameter: "widths",
                ..
            })
        ));
    }
    for alpha in [0.0, 1.0, f64::NAN] {
        let l = LocalResidualConfig {
            alpha,
            ..LocalResidualConfig::default()
        };
        assert!(matches!(
            spm_local_phase1(&data, &argvals, &cfg, &l),
            Err(FdarError::InvalidParameter {
                parameter: "alpha",
                ..
            })
        ));
    }
    // 20 curves → 10 calibration curves; k = ⌈11·0.95⌉ = 11 > 10.
    let small = pack(&curves[..20]);
    assert!(matches!(
        spm_local_phase1(&small, &argvals, &cfg, &local),
        Err(FdarError::InvalidDimension {
            parameter: "data",
            ..
        })
    ));

    let chart = spm_local_phase1(&data, &argvals, &cfg, &local).unwrap();
    let mut new = simulate_curves(3, 30, &mut rng);
    assert!(matches!(
        spm_local_monitor(&chart, &pack(&simulate_curves(3, 29, &mut rng)), &grid(29)),
        Err(FdarError::InvalidDimension {
            parameter: "new_data",
            ..
        })
    ));
    assert!(matches!(
        spm_local_monitor(&chart, &pack(&new), &grid(29)),
        Err(FdarError::InvalidDimension {
            parameter: "argvals",
            ..
        })
    ));
    new[1][4] = f64::INFINITY;
    assert!(matches!(
        spm_local_monitor(&chart, &pack(&new), &argvals),
        Err(FdarError::InvalidParameter {
            parameter: "new_data",
            ..
        })
    ));
}
