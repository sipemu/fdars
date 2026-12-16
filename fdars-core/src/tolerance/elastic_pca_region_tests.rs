//! Tests of the fdasrvf `pcaTB`-compatible tolerance region (GH #98).
//!
//! References: R 4.6.1, fdasrvf 2.6.0, tolerance 3.0.0 (`~/.cache/R-lib`;
//! `pcaTB` needs `R_LIBS=~/.cache/R-lib` so its PSOCK workers load 2.6.0).
//!
//! 1. KM statistic, given R's own draws (exact):
//!    ```r
//!    set.seed(98); n <- 12; p <- 4; B <- 40; P <- 0.99
//!    q.squared <- matrix(rchisq(p * B, df = 1), ncol = p)/n
//!    L <- t(sapply(1:B, function(i) eigen(rwishart(n - 1, p))$values))
//!    # c1, c2, c3, a, T exactly as in tolerance::mvtol.region (method "KM")
//!    quantile(T, 0.95)   # == set.seed(98); mvtol.region(matrix(0, 12, 4), 0.05, 0.99, 40)
//!    ```
//! 2. Closed forms: `mvtol.region(matrix(0, n, p), alpha, c(0.5, P), method = m)[2, 1]`
//!    (tolerance 3.0.0 errors on a scalar `P` for the closed forms: `colnames<-` on a vector).
//! 3. KM distribution across seeds: `sapply(1:200, function(s) { set.seed(s);
//!    mvtol.region(matrix(0, 12, 4), 0.05, 0.99, B = 1000) })` and 20 seeds at `B = 1e5`.
//! 4. Joint FPCA on a fixed-template alignment, all computed by fdasrvf 2.6.0
//!    (data: `elastic_golden::R_DATA`, the #87 set; template = curve 1):
//!    ```r
//!    srsf_grad <- function(f, t) { g <- fdasrvf:::gradient(f, mean(diff(t)))
//!      g / sqrt(abs(g) + .Machine$double.eps) }
//!    qt <- srsf_grad(f[, 1], t)
//!    for (i in 1:n) { q2 <- srsf_grad(f[, i], t)
//!      gam[, i] <- optimum.reparam(qt, t, q2, t, lambda = 0, method = "DP",
//!                                  f1o = f[1, 1], f2o = f[1, i])
//!      fn[, i] <- warp_f_gamma(f[, i], t, gam[, i]); qn[, i] <- srsf_grad(fn[, i], t) }
//!    jp <- jointFPCA(list(fn = fn, qn = qn, q0 = q0, time = t, warping_functions = gam),
//!                    no = 4, C = C, showplot = FALSE)   # C = 1 and C = 2.892836
//!    jp$latent; jp$coef; mahalanobis(jp$coef, colMeans(jp$coef), cov(jp$coef))
//!    ```
//! 5. `pcaTB(f, t, m = 4, B = 1e5, a = 0.05, p = 0.99)` after `set.seed(1)`.
// Literals are R %.17g prints; configs use the external default()+assign idiom.
#![allow(clippy::excessive_precision, clippy::field_reassign_with_default)]
use super::elastic_golden::R_DATA;
use super::mvtol::{
    chi2_quantile_real, gamma_quantile, km_statistic, ncchi2_quantile, quantile_type7,
};
use super::*;
use crate::alignment::{align_to_target_with_config, srsf_transform, KarcherMeanResult};
use crate::elastic_fpca::joint_fpca_from_alignment;
use crate::matrix::FdMatrix;
use rand::rngs::StdRng;
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};

const N: usize = 12;
const M: usize = 41;

fn grid(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1) as f64).collect()
}

/// R column layout (m × n) → n × m `FdMatrix`.
fn from_r(flat: &[f64], n: usize, m: usize) -> FdMatrix {
    let mut d = FdMatrix::zeros(n, m);
    for i in 0..n {
        for j in 0..m {
            d[(i, j)] = flat[j + i * m];
        }
    }
    d
}

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-300)
}

// ─── 1. KM statistic and quantile on R's draws ──────────────────────────────

#[test]
fn km_statistic_matches_r_on_identical_draws() {
    let mut t: Vec<f64> = (0..40)
        .map(|b| km_statistic(&KM_Q2[4 * b..4 * b + 4], &KM_L[4 * b..4 * b + 4], 12, 0.99))
        .collect();
    for (b, (&ours, &r)) in t.iter().zip(KM_T.iter()).enumerate() {
        assert!(rel(ours, r) < 1e-11, "draw {b}: {ours} vs R {r}");
    }
    // tolerance::mvtol.region(..., B = 40) after set.seed(98): 58.052472669886861.
    let k = quantile_type7(&mut t, 0.95);
    assert!(rel(k, 58.052472669886861) < 1e-11, "KM factor {k}");
}

#[test]
fn quantile_type7_matches_r() {
    // R: quantile(c(3, 1, 4, 1, 5, 9, 2, 6), c(0.95, 0.5, 0.1, 0, 1)) =
    //    7.95, 3.5, 1, 1, 9
    let x = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0];
    for (p, want) in [(0.95, 7.95), (0.5, 3.5), (0.1, 1.0), (0.0, 1.0), (1.0, 9.0)] {
        let mut v = x.to_vec();
        assert!((quantile_type7(&mut v, p) - want).abs() < 1e-14, "p = {p}");
    }
}

// ─── 2. Distribution helpers and closed forms ───────────────────────────────

#[test]
fn real_df_quantiles_match_r() {
    // R 4.6.1: qchisq(0.99, 3.7), qchisq(0.05, 44), qgamma(0.05, 16),
    // qchisq(0.99, 4, 1/3), qchisq(0.3, 0.7).
    assert!(rel(chi2_quantile_real(0.99, 3.7), 12.712447074337264) < 1e-12);
    assert!(rel(chi2_quantile_real(0.05, 44.0), 29.787477080861951) < 1e-12);
    assert!(rel(gamma_quantile(0.05, 16.0), 10.035956732274142) < 1e-12);
    assert!(rel(chi2_quantile_real(0.3, 0.7), 0.046948182114086114) < 1e-11);
    // R's qnchisq iterates to ~1e-11 relative only.
    assert!(rel(ncchi2_quantile(0.99, 4.0, 1.0 / 3.0), 14.332657700296423) < 1e-10);
}

#[test]
fn closed_form_factors_match_tolerance_package() {
    use MvTolMethod::*;
    let methods = [
        ArithmeticMean,
        GeometricMean,
        HarmonicMean,
        ModifiedHarmonicMean,
        V11,
        HarmonicMeanV11,
    ];
    // tolerance 3.0.0 mvtol.region(matrix(0, n, p), alpha, c(0.5, P), method = m)[2, 1]
    // for m in AM, GM, HM, MHM, V11, HM.V11.
    let cases: [((usize, usize, f64, f64), [f64; 6]); 3] = [
        (
            (12, 4, 0.05, 0.99),
            [
                21.171210206930159,
                29.238557680375013,
                41.005950839944703,
                46.869848519066515,
                57.694910307252364,
                50.64908452107931,
            ],
        ),
        (
            (30, 2, 0.1, 0.9),
            [
                6.17457185581664,
                6.427479312040262,
                6.7012743698660069,
                6.75493900392018,
                7.2858997427443652,
                6.9091781998946651,
            ],
        ),
        (
            (50, 3, 0.05, 0.95),
            [
                9.7651726655856947,
                10.158320436423374,
                10.559211838977271,
                10.633358100531666,
                12.10306422522973,
                11.075407653082257,
            ],
        ),
    ];
    for ((n, p, alpha, cov), want) in cases {
        for (method, w) in methods.iter().zip(want) {
            let k = mvnorm_tolerance_factor(n, p, alpha, cov, *method, 0, 0).unwrap();
            // Limited by R's noncentral qchisq (~1e-11 relative).
            assert!(rel(k, w) < 1e-9, "{method:?} n={n} p={p}: {k} vs R {w}");
        }
    }
}

#[test]
fn factor_argument_errors() {
    let km = MvTolMethod::KrishnamoorthyMondal;
    assert!(mvnorm_tolerance_factor(4, 4, 0.05, 0.99, km, 100, 1).is_err()); // n <= p
    assert!(mvnorm_tolerance_factor(10, 0, 0.05, 0.99, km, 100, 1).is_err());
    assert!(mvnorm_tolerance_factor(10, 2, 0.0, 0.99, km, 100, 1).is_err());
    assert!(mvnorm_tolerance_factor(10, 2, 0.05, 1.0, km, 100, 1).is_err());
    assert!(mvnorm_tolerance_factor(10, 2, 0.05, 0.9, km, 1, 1).is_err());
    // MHM needs n > p + 2.
    let mhm = MvTolMethod::ModifiedHarmonicMean;
    assert!(mvnorm_tolerance_factor(6, 4, 0.05, 0.9, mhm, 0, 0).is_err());
}

// ─── 3. KM factor: Monte Carlo, compared in distribution ────────────────────

/// fdars and R use different random numbers, so single KM factors are not
/// comparable; their sampling distributions are. R (200 seeds, B = 1000,
/// n = 12, p = 4, α = 0.05, P = 0.99): mean `R_KM1000_MEAN`, sd `R_KM1000_SD`.
/// The same summary over 200 fdars seeds must agree: means within 4 combined
/// standard errors, sd ratio within [0.75, 1.33] (a 99.9 % F(199, 199)
/// interval for the variance ratio is ≈ [0.63, 1.59], i.e. sd ratio
/// [0.79, 1.26]; the band is slightly wider).
#[test]
fn km_factor_distribution_matches_r_across_seeds() {
    let km = MvTolMethod::KrishnamoorthyMondal;
    let ks: Vec<f64> = (0..200u64)
        .map(|s| mvnorm_tolerance_factor(12, 4, 0.05, 0.99, km, 1000, 1000 + 7919 * s).unwrap())
        .collect();
    let mean = ks.iter().sum::<f64>() / 200.0;
    let sd = (ks.iter().map(|k| (k - mean).powi(2)).sum::<f64>() / 199.0).sqrt();
    let se = ((sd * sd + R_KM1000_SD * R_KM1000_SD) / 200.0).sqrt();
    assert!(
        (mean - R_KM1000_MEAN).abs() < 4.0 * se,
        "mean {mean} vs R {R_KM1000_MEAN} (se {se})"
    );
    let ratio = sd / R_KM1000_SD;
    assert!((0.75..1.33).contains(&ratio), "sd {sd} vs R {R_KM1000_SD}");
}

/// pcaTB's setting (B = 1e5). R over 20 seeds: mean `R_KM1E5_MEAN`, sd
/// `R_KM1E5_SD`. One fdars run must fall within 4 sd (√(1 + 1/20) for the
/// uncertainty of R's mean) of R's mean, and within 4·√2 sd of the single
/// value pcaTB returned for the #87 data (67.4942744228, `set.seed(1)`).
#[test]
fn km_factor_at_pcatb_budget_matches_r() {
    let km = MvTolMethod::KrishnamoorthyMondal;
    let k = mvnorm_tolerance_factor(12, 4, 0.05, 0.99, km, 100_000, 98).unwrap();
    let tol = 4.0 * R_KM1E5_SD * (1.0 + 1.0 / 20.0_f64).sqrt();
    assert!(
        (k - R_KM1E5_MEAN).abs() < tol,
        "{k} vs R mean {R_KM1E5_MEAN} ± {tol}"
    );
    assert!((k - 67.4942744228).abs() < 4.0 * 2.0_f64.sqrt() * R_KM1E5_SD);
    // Same seed ⇒ identical factor (thread-count independent chunked seeding).
    assert_eq!(
        k,
        mvnorm_tolerance_factor(12, 4, 0.05, 0.99, km, 100_000, 98).unwrap()
    );
}

/// Coverage simulation: for normal samples, the KM region must contain at
/// least `P` of the population in ≈ `1 − α` of the samples, whereas the naive
/// known-parameter region `k = χ²_{p;P}` does so far less often.
#[test]
fn km_region_has_nominal_confidence_on_normal_samples() {
    let (n, p, alpha, cov_p) = (15usize, 3usize, 0.05, 0.9);
    let km = MvTolMethod::KrishnamoorthyMondal;
    let k = mvnorm_tolerance_factor(n, p, alpha, cov_p, km, 20_000, 3).unwrap();
    let k_naive = chi2_quantile_real(cov_p, p as f64);
    let sd = [2.0, 1.0, 0.5];
    let mut rng = StdRng::seed_from_u64(2026);
    let draw = |rng: &mut StdRng| -> Vec<f64> {
        sd.iter()
            .map(|s| s * <StandardNormal as Distribution<f64>>::sample(&StandardNormal, rng))
            .collect()
    };
    let (reps, n_pop) = (300, 6000);
    let (mut ok, mut ok_naive) = (0usize, 0usize);
    for _ in 0..reps {
        let mut x = FdMatrix::zeros(n, p);
        for i in 0..n {
            let v = draw(&mut rng);
            for j in 0..p {
                x[(i, j)] = v[j];
            }
        }
        let (mean, cov) = super::elastic_pca_region::mean_and_cov(&x);
        let inv = super::elastic_pca_region::invert_spd(&cov).unwrap();
        let (mut inside, mut inside_naive) = (0usize, 0usize);
        for _ in 0..n_pop {
            let d2 = super::elastic_pca_region::mahalanobis_sq_with(&draw(&mut rng), &mean, &inv);
            inside += usize::from(d2 <= k);
            inside_naive += usize::from(d2 <= k_naive);
        }
        ok += usize::from(inside as f64 / n_pop as f64 >= cov_p);
        ok_naive += usize::from(inside_naive as f64 / n_pop as f64 >= cov_p);
    }
    let conf = ok as f64 / reps as f64;
    let conf_naive = ok_naive as f64 / reps as f64;
    // Binomial sd at 0.95 with 300 reps: 0.0126; the content estimate itself
    // has sd ≈ 0.004, which blurs the indicator near the boundary.
    assert!((0.90..=0.99).contains(&conf), "KM confidence {conf}");
    assert!(conf_naive < 0.6, "naive χ² region confidence {conf_naive}");
}

// ─── 4. Joint FPCA + region vs fdasrvf 2.6.0 on an identical alignment ──────

fn fdasrvf_dp() -> crate::alignment::WarpOptimConfig {
    ElasticPcaToleranceConfig::default().warp
}

/// fdasrvf-equivalent fixed-template alignment (template = curve 1) as a
/// `KarcherMeanResult`.
fn fixed_template_alignment() -> (KarcherMeanResult, Vec<f64>) {
    let t = grid(M);
    let data = from_r(&R_DATA, N, M);
    let template = data.row(0);
    let aln = align_to_target_with_config(&data, &template, &t, &fdasrvf_dp()).unwrap();
    let q = srsf_transform(&FdMatrix::from_slice(&template, 1, M).unwrap(), &t).row(0);
    let k = KarcherMeanResult::new(template, q, aln.gammas, aln.aligned_data, 0, true, None);
    (k, t)
}

#[test]
fn alignment_stage_reproduces_fdasrvf_dp() {
    let (k, _) = fixed_template_alignment();
    // Curve 5's warp (R column 5) from optimum.reparam(method = "DP").
    for j in 0..M {
        assert!((k.gammas[(4, j)] - R_GAM5[j]).abs() < 1e-12, "gamma[{j}]");
    }
}

fn check_against_r(c: f64, latent: &[f64], coef: &[f64], mahal: &[f64]) {
    let (k, t) = fixed_template_alignment();
    let mut cfg = ElasticPcaToleranceConfig::default();
    cfg.balance_c = Some(c);
    cfg.method = MvTolMethod::ArithmeticMean;
    let region = elastic_pca_tolerance_region_from_karcher(&k, &t, &cfg).unwrap();
    assert_eq!(region.augmentation_index, 19); // R id = round(41/2) = 20 (1-based)
    for (a, b) in region.joint.eigenvalues.iter().zip(latent) {
        assert!(rel(*a, *b) < 1e-7, "eigenvalue {a} vs R {b}");
    }
    for comp in 0..4 {
        let ours = region.joint.scores.column(comp);
        let theirs = &coef[comp * N..(comp + 1) * N];
        let sign = if ours.iter().zip(theirs).map(|(a, b)| a * b).sum::<f64>() < 0.0 {
            -1.0
        } else {
            1.0
        };
        let scale = theirs.iter().map(|v| v.abs()).fold(0.0, f64::max);
        for i in 0..N {
            assert!(
                (sign * ours[i] - theirs[i]).abs() < 1e-6 * scale,
                "C={c} comp {comp} curve {i}: {} vs R {}",
                sign * ours[i],
                theirs[i]
            );
        }
    }
    for (i, (a, b)) in region.training_mahalanobis_sq.iter().zip(mahal).enumerate() {
        assert!(
            rel(*a, *b) < 1e-6,
            "C={c} Mahalanobis² curve {i}: {a} vs R {b}"
        );
    }
    // AM factor equals tolerance::mvtol.region(coef, 0.05, 0.99, method = "AM").
    assert!(rel(region.tolerance_factor, 21.171210206930159) < 1e-9);
}

#[test]
fn joint_fpca_region_matches_fdasrvf_c1() {
    check_against_r(1.0, &R_LATENT_C1, &R_COEF_C1, &R_MAHAL_C1);
}

#[test]
fn joint_fpca_region_matches_fdasrvf_c_pcatb() {
    check_against_r(2.892836, &R_LATENT_C2, &R_COEF_C2, &R_MAHAL_C2);
}

// ─── Invariants ─────────────────────────────────────────────────────────────

#[test]
fn training_projection_and_trace_identity() {
    let (k, t) = fixed_template_alignment();
    let mut cfg = ElasticPcaToleranceConfig::default();
    cfg.balance_c = Some(1.5);
    cfg.n_mc = 500;
    let r = elastic_pca_tolerance_region_from_karcher(&k, &t, &cfg).unwrap();
    // Projecting the training alignment reproduces the SVD scores.
    let s = r.project_aligned(&k.aligned_data, &k.gammas).unwrap();
    let scale = r
        .joint
        .scores
        .as_slice()
        .iter()
        .map(|v| v.abs())
        .fold(0.0, f64::max);
    for (a, b) in s.as_slice().iter().zip(r.joint.scores.as_slice()) {
        assert!((a - b).abs() < 1e-10 * scale);
    }
    // Σᵢ (xᵢ − x̄)ᵀ S⁻¹ (xᵢ − x̄) = (n − 1)·p exactly.
    let total: f64 = r.training_mahalanobis_sq.iter().sum();
    assert!((total - 11.0 * 4.0).abs() < 1e-9, "{total}");
    // Score covariance is diag(eigenvalues).
    for a in 0..4 {
        for b in 0..4 {
            let want = if a == b { r.joint.eigenvalues[a] } else { 0.0 };
            assert!((r.score_cov[(a, b)] - want).abs() < 1e-9 * r.joint.eigenvalues[0]);
        }
    }
    // contains_scores agrees with training Mahalanobis distances.
    for i in 0..N {
        let inside = r.contains_scores(&r.joint.scores.row(i)).unwrap();
        assert_eq!(inside, r.training_mahalanobis_sq[i] <= r.tolerance_factor);
    }
    assert!(r.mahalanobis_sq(&[0.0; 3]).is_err());
}

#[test]
fn fdars_augmentation_index_reproduces_joint_fpca_from_alignment() {
    let (k, t) = fixed_template_alignment();
    let mut cfg = ElasticPcaToleranceConfig::default();
    cfg.balance_c = Some(2.0);
    cfg.augmentation_index = Some(M / 2);
    cfg.n_mc = 100;
    let r = elastic_pca_tolerance_region_from_karcher(&k, &t, &cfg).unwrap();
    let j = joint_fpca_from_alignment(&k.aligned_data, None, &k.gammas, &t, 4, Some(2.0)).unwrap();
    assert_eq!(r.joint, j);
}

#[test]
fn region_errors() {
    let (k, t) = fixed_template_alignment();
    let mut cfg = ElasticPcaToleranceConfig::default();
    cfg.ncomp = 0;
    assert!(elastic_pca_tolerance_region_from_karcher(&k, &t, &cfg).is_err());
    let mut cfg = ElasticPcaToleranceConfig::default();
    cfg.augmentation_index = Some(M);
    assert!(elastic_pca_tolerance_region_from_karcher(&k, &t, &cfg).is_err());
    let mut cfg = ElasticPcaToleranceConfig::default();
    cfg.balance_c = Some(-1.0);
    assert!(elastic_pca_tolerance_region_from_karcher(&k, &t, &cfg).is_err());
    let cfg = ElasticPcaToleranceConfig::default();
    assert!(elastic_pca_tolerance_region_from_karcher(&k, &t[..40], &cfg).is_err());
    let small = FdMatrix::zeros(2, M);
    assert!(elastic_pca_tolerance_region(&small, &t, &cfg).is_err());
}

// ─── 5. Full pipeline vs pcaTB (measured) and functional coverage ───────────

/// Full pipeline on the #87 data vs `pcaTB`: same `C`, fdars Karcher mean with
/// fdasrvf 2.6.0's DP vs `time_warping`. The Karcher stages differ (spline
/// SRSFs, template and centring in `time_warping`), so this is a measured
/// bound, not parity.
#[test]
fn full_pipeline_vs_pcatb_measured() {
    let t = grid(M);
    let data = from_r(&R_DATA, N, M);
    let mut cfg = ElasticPcaToleranceConfig::default();
    cfg.balance_c = Some(2.8928356813031013);
    let r = elastic_pca_tolerance_region(&data, &t, &cfg).unwrap();
    let ev = &r.joint.eigenvalues;
    let total_ours: f64 = ev.iter().sum();
    let total_r: f64 = R_PCATB_LATENT.iter().sum();
    let e_total = rel(total_ours, total_r);
    let e_first = rel(ev[0], R_PCATB_LATENT[0]);
    // Measured 2026-12-16: e_total = 3.60e-3, e_first = 3.40e-3 (eigenvalues
    // 45.77 / 7.89 / 4.57 / 3.54 vs R 45.61 / 8.16 / 4.82 / 3.40); k = 67.33
    // (R pcaTB 67.49; R mean over 20 seeds 67.05 ± 0.28).
    assert!(e_total < MEASURED_TOTAL, "total variance rel err {e_total}");
    assert!(
        e_first < MEASURED_FIRST,
        "first eigenvalue rel err {e_first}"
    );
    assert!((r.tolerance_factor - 67.4942744228).abs() < 4.0 * 2.0_f64.sqrt() * R_KM1E5_SD);
}

/// Out-of-sample sanity: new curves from the training model fall in the
/// region at least at the nominal rate (the region is a `(P, 1 − α)`
/// tolerance region, so it over-covers on average); membership decreases as
/// the peak is shifted away from the training distribution. (A doubled amplitude is *not* a valid
/// out-of-model probe here: with the automatic `C` the retained components are
/// phase-dominated, and the region only constrains the retained subspace.)
#[test]
fn functional_coverage_sanity() {
    let (n, m) = (30, 31);
    let t = grid(m);
    let mut rng = StdRng::seed_from_u64(98);
    let gen = |rows: usize, shift: f64, rng: &mut StdRng| {
        let mut d = FdMatrix::zeros(rows, m);
        for i in 0..rows {
            let z: [f64; 3] = std::array::from_fn(|_| {
                <StandardNormal as Distribution<f64>>::sample(&StandardNormal, rng)
            });
            let a = 1.0 + 0.15 * z[0];
            let s = shift + 0.05 * z[1];
            let b = 0.2 * z[2];
            for j in 0..m {
                d[(i, j)] = a * (-(t[j] - 0.5 - s).powi(2) / 0.02).exp() + b * t[j];
            }
        }
        d
    };
    let train = gen(n, 0.0, &mut rng);
    let mut cfg = ElasticPcaToleranceConfig::default();
    cfg.ncomp = 3;
    cfg.coverage = 0.9;
    cfg.n_mc = 5_000;
    let region = elastic_pca_tolerance_region(&train, &t, &cfg).unwrap();
    let new_in = region.contains_curves(&gen(200, 0.0, &mut rng)).unwrap();
    let rate_in = new_in.iter().filter(|&&b| b).count() as f64 / 200.0;
    let rates: Vec<f64> = [0.1, 0.2, 0.3]
        .iter()
        .map(|&shift| {
            let inside = region.contains_curves(&gen(100, shift, &mut rng)).unwrap();
            inside.iter().filter(|&&b| b).count() as f64 / 100.0
        })
        .collect();
    // Conservative region: at least the nominal P = 0.9 (minus MC slack).
    assert!(rate_in >= 0.8, "in-model membership {rate_in}");
    // Membership falls as the peak moves away (phase shift in units of the
    // training shift sd 0.05: 2, 4, 6 sd). Measured 2026-12-16: 0.995 in-model,
    // [0.95, 0.57, 0.34] shifted. Not ~0 at 6 sd: the shooting vectors of
    // large warps saturate (PC1 of a 0.3 shift ≈ 7.5 vs a training max of
    // 7.2), so part of the shift lands outside the retained 3-d subspace,
    // which the region does not constrain.
    assert!(
        rate_in >= rates[0] && rates[0] >= rates[1] && rates[1] >= rates[2],
        "{rates:?}"
    );
    assert!(rates[2] <= 0.5, "membership at 6 sd shift {}", rates[2]);
}

// ─── R reference values ─────────────────────────────────────────────────────
const KM_Q2: [f64; 160] = [
    0.050978174890394364,
    0.014181020091741601,
    0.005328753560950025,
    0.00330794183663183,
    0.025692206454672392,
    0.0937852417423375,
    0.24397145005761642,
    0.0061330230505030085,
    0.00019312910694804333,
    0.37567367542713187,
    0.0009062683430786063,
    0.029064623919799085,
    0.12108236942926036,
    0.03527377819739428,
    0.049453859888481354,
    0.1448454297985028,
    0.013117126011620567,
    0.0009925865080639394,
    0.06132661199204418,
    0.02563579881541518,
    0.018877392234805616,
    0.20832393080356867,
    0.2972058950241621,
    0.005070916905349794,
    0.12106284055019788,
    0.008778326498516247,
    0.015716150187144423,
    0.12051948528923499,
    0.11762618304605167,
    0.24112408484134462,
    0.14092506436340385,
    0.12240830968251294,
    0.0033624052967660043,
    0.06298919948951494,
    0.04315173312621561,
    0.0016260475320573195,
    0.03073596639176195,
    7.370671303359304e-07,
    0.09455962716619441,
    0.20867905067922377,
    0.042039713314494076,
    0.0002067189966673821,
    0.0060294238285643125,
    0.021561926829094583,
    0.13855831825825823,
    0.21279764766625164,
    0.013770671116519091,
    0.06513804473737868,
    0.03661143949330643,
    0.02263258228821075,
    0.04010258627653623,
    0.19432572647650762,
    0.02901083431674371,
    0.1166312377270285,
    0.0400072626210829,
    0.2773574894720271,
    0.3082086657343583,
    0.43780317383000117,
    0.1093680274803918,
    0.00020557056468629224,
    0.001981362613376788,
    0.04307917138942571,
    0.04847819862594809,
    0.007156981337309601,
    0.05990854134053566,
    0.02418150689838022,
    0.025510111967088547,
    0.015608350637873596,
    0.0021211759175958724,
    0.0010959611591512919,
    0.2045855391865222,
    0.1811218826746848,
    0.34314506015287854,
    0.000983776697607648,
    0.11824741055362027,
    0.431469813589579,
    0.09849821824820172,
    0.07072270492635555,
    0.014533328489539773,
    4.247774340627613e-05,
    0.17339122106726146,
    0.12773660667703998,
    0.0005358750022110584,
    0.058802484093343356,
    0.02141825272096057,
    0.0024247756473428036,
    0.0009198148860743551,
    0.05263796749149666,
    0.000892098424175845,
    0.022279897285049744,
    0.3459000571582464,
    0.059651748562165124,
    0.02659624343334674,
    0.015243410285286266,
    0.002417759442192627,
    0.05710669755307965,
    0.0162084552765811,
    0.009977805045398394,
    0.028106972544737766,
    0.06048233631238734,
    2.5759417643914225e-06,
    0.4890895281927336,
    0.14956060819228803,
    0.0024307469178274205,
    0.02635019784923869,
    0.003611360394551281,
    0.03842751073587936,
    0.0122757634087213,
    0.048601437099950816,
    0.024919161487346037,
    0.1468440549349287,
    0.15049865625313882,
    0.12087695818318223,
    0.023949896964035877,
    0.030788527969046627,
    0.05449422344181474,
    0.1289999413281062,
    0.06094153108467138,
    0.0401178354796826,
    0.0733662050215178,
    0.16974985080886937,
    0.030986614496979484,
    0.0006724981952911994,
    0.16349830556519576,
    0.022286104815995716,
    0.06732687172508338,
    0.020490866576430556,
    0.0738829523003987,
    0.14963125269918312,
    0.1196567340683113,
    0.06548977349594849,
    1.0007081313417302e-05,
    0.21897840089798626,
    0.10007287188243259,
    0.20755831811699668,
    0.017590832618900373,
    0.00013356307537896892,
    0.06011526455023769,
    0.00014099862284072074,
    0.038552252492156186,
    0.0850790091603177,
    0.3017659824411419,
    0.028677179378516382,
    0.13459213346156332,
    0.0012351291126771232,
    0.03829594661191407,
    0.07948661366264323,
    0.020387507165362705,
    0.006092325173666001,
    0.004953646385366378,
    0.0824249686117505,
    0.0717356468297107,
    0.00658582635596741,
    0.049176176271963884,
    0.026998783700751983,
    0.014275934991020372,
    0.08915154015105552,
    0.10498888092743931,
    0.03152937613522682,
    0.02318059794970273,
];
const KM_L: [f64; 160] = [
    21.634415440950413,
    15.418493869135542,
    13.312465725560646,
    3.196162632714341,
    32.80666940067544,
    23.64813821928604,
    13.611818720229955,
    2.4790233316572596,
    17.418391161736125,
    14.108839109304437,
    5.306953764770874,
    3.009061013707492,
    22.268190175978905,
    9.59117871187517,
    8.747349917048144,
    3.7499693804771534,
    14.674404056515055,
    13.154494686533168,
    5.203983672018029,
    4.737519145634813,
    19.090921373234277,
    15.409535928799379,
    7.497831725583163,
    2.3997578438483242,
    16.05484820976993,
    9.357990563436967,
    7.311697663314618,
    4.557126918537762,
    34.11776705881314,
    15.784709415180822,
    12.244363671717494,
    5.424236308722949,
    19.05937541515032,
    10.371709881847853,
    5.307257722922662,
    4.039357421905665,
    16.439146067954695,
    13.252712605815065,
    7.437552064372133,
    2.0876084456982995,
    24.062108033639884,
    12.094297205126527,
    6.0928438165993475,
    1.4260837592422493,
    36.77026411631487,
    11.0956974954597,
    4.840583100591612,
    1.5373466915913658,
    21.996407831399054,
    9.261260678994436,
    3.938047843465336,
    2.018505037076308,
    35.77615939727778,
    18.186363442576532,
    10.795800625443665,
    7.04184184285716,
    33.861630011377756,
    11.193451842431447,
    9.956903706572634,
    5.1446539907821744,
    20.70986803847355,
    10.423295789604971,
    7.609043149273482,
    4.319385281315862,
    25.816023767097874,
    8.499062953808899,
    6.640454127410658,
    2.1631571820809525,
    23.27536339624715,
    13.90967880327266,
    7.35688188778515,
    1.692637605258163,
    26.044769013319783,
    10.173274914361121,
    5.068283514327555,
    1.2535544854810001,
    21.410225979282018,
    15.836129846504424,
    6.780698995546974,
    2.591840268947941,
    23.314772600618547,
    11.78192982803204,
    8.822525711766858,
    2.601159846306854,
    10.666676288715877,
    4.802785691476088,
    2.723517911410737,
    1.8498216627423354,
    17.468199919011965,
    15.112886715362233,
    10.932981055091307,
    3.0104016947276455,
    22.21821194793931,
    18.358534400438653,
    11.48048755299203,
    1.4103653410908805,
    20.19972470862156,
    14.388516921370083,
    5.635865674844601,
    2.8294543124419422,
    19.14526223756187,
    11.696957516200879,
    8.7437329816849,
    3.477828664047286,
    20.124231653884948,
    11.952421897061068,
    7.293004909774572,
    4.160007822658311,
    17.884634063873882,
    12.077760234980131,
    6.874614056036966,
    1.6063691937239462,
    28.283993191543324,
    13.197828824125008,
    7.963396802874106,
    3.333382896054644,
    16.501376747165153,
    12.514920948270966,
    7.537254146284948,
    3.1013147441629156,
    18.323969055018715,
    9.523232636689112,
    5.0304229737498884,
    2.101082503767643,
    11.509356824150807,
    9.295347599277871,
    5.691244112914009,
    2.468052727950803,
    29.14745794034277,
    16.133819911945494,
    10.278975044649382,
    2.3548714111959455,
    21.436232707839746,
    9.844409854476247,
    5.96662516017947,
    1.986161849458055,
    23.38893654284066,
    8.634675297871421,
    5.856001485926011,
    4.193890853357786,
    21.4330097332935,
    12.179433516481819,
    8.347787766717543,
    0.9807182322788108,
    23.385036877546725,
    16.901555776308342,
    6.822238334627373,
    4.2694423693445,
    14.737978226329368,
    11.11944793303627,
    4.417648064854118,
    3.118786776650705,
    18.321513254551757,
    12.556719901741623,
    6.791542821485676,
    1.5567241793916526,
    20.870763612701758,
    13.407943597308922,
    6.100964509906442,
    3.755758089780239,
];
const KM_T: [f64; 40] = [
    25.30527373579775,
    31.680450254825043,
    30.340082180913083,
    26.018418841826467,
    23.2199945477698,
    34.767515572639105,
    22.97569389083859,
    18.006253629455774,
    24.8654605305369,
    44.91069657975912,
    55.85288806627661,
    54.98191936676599,
    48.560836240183775,
    15.760769246491972,
    19.050648943305212,
    21.765418186960666,
    38.505279595890016,
    53.48673845430596,
    82.5615023218003,
    31.855458204808606,
    32.98807680235723,
    53.030321629698875,
    28.893235929003147,
    56.76252374083886,
    31.832031205210853,
    25.680592390220934,
    22.261149103413032,
    55.43117257202745,
    26.51638160849578,
    29.22689705892755,
    44.85494885837855,
    37.04894118705993,
    33.63984465745297,
    42.49118886986702,
    24.176582490082595,
    86.79136505088964,
    21.98813238091533,
    32.30678160816378,
    51.11581271877247,
    24.942973386889435,
];
const R_LATENT_C1: [f64; 4] = [
    18.047680901299483,
    1.9260904329999804,
    1.118589548058272,
    0.512454408954556,
];
const R_COEF_C1: [f64; 48] = [
    3.992222627798127,
    2.167062480594484,
    -5.29411146670443,
    -0.2988540216109318,
    -6.486337835673244,
    3.3393412566235137,
    -2.8669159412384424,
    3.352249473634829,
    -6.944547846684148,
    3.1909226707696527,
    3.8130357699297033,
    2.035932832560887,
    2.8975141521638488,
    -0.9218497423877583,
    0.548313597584922,
    -1.7636365007595527,
    1.3243978527820306,
    -0.8237293889995223,
    -1.922436212904291,
    0.765170452682357,
    0.3866400155889991,
    0.8648179189924838,
    -0.7004537641028132,
    -0.6547483806407058,
    0.6865711040971267,
    -1.018170264604038,
    -0.6570058361520532,
    -1.232927134996107,
    -0.1947663430787237,
    1.3048170019634941,
    1.1277405705100727,
    -0.14016360889004176,
    0.8751030629382137,
    -1.2461840147027718,
    1.54584885148663,
    -1.0508633885718002,
    -0.933869184488834,
    -0.6109030770230118,
    0.3433804831751459,
    -0.7136096620977241,
    -0.3934453407148603,
    0.06182733052892237,
    0.5608582082579797,
    1.5636023521768918,
    0.024608473433116826,
    0.7811137605201932,
    -0.37438199731943356,
    -0.30918134644838535,
];
const R_MAHAL_C1: [f64; 12] = [
    7.365210050581815,
    2.356447573436136,
    2.325051081601632,
    3.972510148611561,
    3.577845129575145,
    2.499665830255753,
    4.125005604610219,
    5.715067700992691,
    3.435597257164928,
    3.5314295500976973,
    3.4701490710517424,
    1.6260210020206805,
];
const R_LATENT_C2: [f64; 4] = [
    32.75727137133187,
    9.140452284357242,
    3.413526566695871,
    2.053105921369768,
];
const R_COEF_C2: [f64; 48] = [
    4.964090718571134,
    4.115060823164557,
    -7.437064820957227,
    -1.0851374566843093,
    -8.72968971774148,
    4.137435297749263,
    -4.037924775711506,
    4.880568841227638,
    -8.69808500029757,
    4.89735755332251,
    5.033155947180324,
    1.9602325901766706,
    6.949609887173314,
    -1.8224040180363563,
    0.537705609479652,
    -4.2010451028743345,
    3.060730912401283,
    -1.2179736496291138,
    -3.437103959525099,
    1.146299290584833,
    1.2150550133880178,
    0.6323729548566778,
    -0.7125028650914904,
    -2.1507440727273854,
    -2.694318511285797,
    -2.1289895533209795,
    1.0151116467368082,
    -1.411462124581153,
    -0.2282176503891892,
    0.5897848049310078,
    -0.7018167453431193,
    4.169904630575913,
    0.4757800911852976,
    1.869514631547321,
    -0.8490237167228508,
    -0.10626750333325988,
    0.8821631878049243,
    -0.5637376910684353,
    -0.22721226465520594,
    -1.244208285071665,
    -1.3798245086366774,
    -0.18866447147717258,
    3.7333529746159075,
    0.5546549761059333,
    0.1408372832285426,
    -0.13200196319499258,
    0.3135149224526014,
    -1.8888741601037609,
];
const R_MAHAL_C2: [f64; 12] = [
    8.541833386865456,
    2.362916526966134,
    2.047127730136978,
    3.3044228690595183,
    4.2939244265992365,
    0.8041174960866267,
    8.723203407142545,
    6.114647343788032,
    2.5471097895851433,
    1.808306402364029,
    1.087931156173031,
    2.3644594652332676,
];
const R_GAM5: [f64; 41] = [
    0.0,
    0.0025000000000000005,
    0.005000000000000001,
    0.0075000000000000015,
    0.010000000000000002,
    0.0125,
    0.015000000000000003,
    0.0175,
    0.020000000000000004,
    0.022500000000000003,
    0.025,
    0.05,
    0.08750000000000005,
    0.125,
    0.16666666666666669,
    0.20833333333333331,
    0.25,
    0.275,
    0.28750000000000003,
    0.30000000000000004,
    0.325,
    0.35000000000000003,
    0.3666666666666667,
    0.38333333333333336,
    0.4,
    0.415,
    0.43,
    0.445,
    0.46,
    0.47500000000000003,
    0.4875,
    0.5,
    0.52,
    0.54,
    0.56,
    0.5800000000000001,
    0.6000000000000001,
    0.625,
    0.675,
    0.75,
    1.0,
];
const R_KM1000_MEAN: f64 = 66.666876489415955;
const R_KM1000_SD: f64 = 2.8664589695065534;
const R_KM1E5_MEAN: f64 = 67.05043882575302;
const R_KM1E5_SD: f64 = 0.27921266332899825;
/// `pcaTB(...)$pca$latent` (#87 data, `set.seed(1)`; `$pca$C` = 2.8928356813031013).
const R_PCATB_LATENT: [f64; 4] = [
    45.613168202393602,
    8.1585623907627802,
    4.8224496278832421,
    3.3983405894421783,
];
const MEASURED_TOTAL: f64 = 5e-3;
const MEASURED_FIRST: f64 = 5e-3;
