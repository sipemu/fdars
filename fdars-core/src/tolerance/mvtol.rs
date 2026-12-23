//! Multivariate normal tolerance-region factors (port of R `tolerance` 3.0.0
//! `mvtol.region`).
//!
//! A `(P, 1 − α)` tolerance region for a `p`-variate normal sample of size `n`
//! is the hyper-ellipsoid
//!
//! ```text
//! { x : (x − x̄)ᵀ S⁻¹ (x − x̄) ≤ k },   S = sample covariance (divisor n − 1),
//! ```
//!
//! chosen so that, with confidence `1 − α`, it contains at least a fraction
//! `P` of the population. The factor `k` depends only on `(n, p, α, P)`, not
//! on the data: it is a pivotal quantity. [`mvnorm_tolerance_factor`] computes
//! it with the Krishnamoorthy–Mondal Monte Carlo method (the `tolerance`
//! package default, used by fdasrvf `pcaTB`) or one of the closed-form
//! approximations of the same function.

use crate::distributions::{ln_gamma, reg_gamma_p};
use crate::error::FdarError;
use crate::iter_maybe_parallel;
use rand::rngs::StdRng;
use rand::SeedableRng;
use rand_distr::{ChiSquared, Distribution, StandardNormal};
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

/// Method for the multivariate normal tolerance factor (R `tolerance`
/// `mvtol.region(method = ...)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum MvTolMethod {
    /// `"KM"`: Krishnamoorthy–Mondal (2006) Monte Carlo over chi-square and
    /// Wishart eigenvalue draws. The `tolerance` package default and the
    /// method of fdasrvf `pcaTB`. Uses `n_mc` draws and the seed.
    #[default]
    KrishnamoorthyMondal,
    /// `"AM"`: arithmetic-mean approximation, `p(n−1)χ²_{p,p/n;P} / χ²_{(n−1)p;α}`.
    ArithmeticMean,
    /// `"GM"`: geometric-mean approximation.
    GeometricMean,
    /// `"HM"`: harmonic-mean approximation.
    HarmonicMean,
    /// `"MHM"`: modified harmonic-mean approximation (needs `n > p + 2`).
    ModifiedHarmonicMean,
    /// `"V11"`: Wishart-partition approximation, `(n−1)χ²_{p,p/n;P} / χ²_{n−p;α}`.
    V11,
    /// `"HM.V11"`: hybrid of `HM` and `V11` (needs `n > p + 2`).
    HarmonicMeanV11,
}

/// Draws per independently seeded Monte Carlo chunk (chunk `k` uses
/// `seed + k`), so the result does not depend on the thread count.
const KM_CHUNK: usize = 1024;

/// Tolerance factor `k` of the `(P, 1 − α)` multivariate normal tolerance
/// region `{x : (x − x̄)ᵀ S⁻¹ (x − x̄) ≤ k}` (R `tolerance` 3.0.0
/// `mvtol.region(x, alpha, P, B, method)` with `n = nrow(x)`, `p = ncol(x)`).
///
/// The factor is a function of `(n, p, α, P)` only. For
/// [`MvTolMethod::KrishnamoorthyMondal`] it is a Monte Carlo estimate from
/// `n_mc` draws (`B` in R): for each draw, `q²ⱼ ~ χ²₁/n` and the eigenvalues
/// `Lⱼ` of a Wishart(`n − 1`, `I_p`) matrix (Bartlett decomposition, as
/// `tolerance::rwishart`) give `c_r = Σⱼ (1 + r·q²ⱼ)/Lⱼ^r` (r = 1, 2, 3),
/// `a = c₂³/c₃²` and `T = (n − 1)(√(c₂/a)(χ²_{a;P} − a) + c₁)`; the factor is
/// the type-7 sample quantile of `T` at `1 − α`. The draws come from `seed`
/// (fdars' generator, not R's), so only the distribution of the estimate is
/// comparable with R; its Monte Carlo standard error shrinks as `1/√n_mc`.
/// The closed-form methods ignore `n_mc` and `seed`.
///
/// # Errors
/// [`FdarError::InvalidParameter`] if `p == 0`, `n ≤ p` (the Wishart needs
/// `n − 1 ≥ p`), `alpha` or `coverage` is outside `(0, 1)`, `n_mc < 2` for the
/// Monte Carlo method, or a closed-form method's degrees of freedom are not
/// positive (`MHM` / `HM.V11` need `n > p + 2`).
///
/// # Examples
/// ```
/// use fdars_core::tolerance::{mvnorm_tolerance_factor, MvTolMethod};
///
/// // Closed form (deterministic): tolerance::mvtol.region(x, 0.05, 0.99, method = "AM")
/// let am = mvnorm_tolerance_factor(12, 4, 0.05, 0.99, MvTolMethod::ArithmeticMean, 0, 0)?;
/// // Monte Carlo (pcaTB's method)
/// let km = mvnorm_tolerance_factor(12, 4, 0.05, 0.99, MvTolMethod::KrishnamoorthyMondal, 2000, 1)?;
/// assert!(am > 13.28 && km > 13.28); // both exceed the known-parameter χ²₄ quantile
/// # Ok::<(), fdars_core::FdarError>(())
/// ```
#[must_use = "Monte Carlo tolerance factor whose result should not be discarded"]
pub fn mvnorm_tolerance_factor(
    n: usize,
    p: usize,
    alpha: f64,
    coverage: f64,
    method: MvTolMethod,
    n_mc: usize,
    seed: u64,
) -> Result<f64, FdarError> {
    validate_factor_args(n, p, alpha, coverage)?;
    match method {
        MvTolMethod::KrishnamoorthyMondal => {
            if n_mc < 2 {
                return Err(FdarError::InvalidParameter {
                    parameter: "n_mc",
                    message: format!("Monte Carlo draws must be >= 2, got {n_mc}"),
                });
            }
            Ok(km_factor(n, p, alpha, coverage, n_mc, seed))
        }
        _ => closed_form_factor(n, p, alpha, coverage, method),
    }
}

fn validate_factor_args(n: usize, p: usize, alpha: f64, coverage: f64) -> Result<(), FdarError> {
    if p == 0 || n <= p {
        return Err(FdarError::InvalidParameter {
            parameter: "n/p",
            message: format!("need p >= 1 and n > p (Wishart df n-1 >= p), got n={n}, p={p}"),
        });
    }
    for (name, v) in [("alpha", alpha), ("coverage", coverage)] {
        if !(v > 0.0 && v < 1.0) {
            return Err(FdarError::InvalidParameter {
                parameter: name,
                message: format!("must be in (0, 1), got {v}"),
            });
        }
    }
    Ok(())
}

// ─── Krishnamoorthy–Mondal Monte Carlo ──────────────────────────────────────

/// One KM statistic `T` from the draws `q²` (already divided by `n`) and the
/// Wishart eigenvalues `eig` (same length `p`, any order matched to `q²`).
pub(crate) fn km_statistic(q2: &[f64], eig: &[f64], n: usize, coverage: f64) -> f64 {
    let (mut c1, mut c2, mut c3) = (0.0, 0.0, 0.0);
    for (&q, &l) in q2.iter().zip(eig) {
        c1 += (1.0 + q) / l;
        c2 += (1.0 + 2.0 * q) / (l * l);
        c3 += (1.0 + 3.0 * q) / (l * l * l);
    }
    let a = c2 * c2 * c2 / (c3 * c3);
    (n as f64 - 1.0) * ((c2 / a).sqrt() * (chi2_quantile_real(coverage, a) - a) + c1)
}

/// R `quantile(x, prob, type = 7)`. `x` is sorted in place.
pub(crate) fn quantile_type7(x: &mut [f64], prob: f64) -> f64 {
    x.sort_by(f64::total_cmp);
    let index = (x.len() - 1) as f64 * prob; // 0-based
    let lo = index.floor() as usize;
    let hi = index.ceil() as usize;
    let h = index - lo as f64;
    if hi == lo || x[hi] == x[lo] {
        x[lo]
    } else {
        (1.0 - h) * x[lo] + h * x[hi]
    }
}

/// Eigenvalues (descending) of a Wishart(`df`, `I_p`) draw built like
/// `tolerance::rwishart`: `X` upper triangular with `X_jj = √χ²_{df−j}` and
/// standard normal entries above the diagonal; `W = XᵀX`. No user data enters `W`,
/// so it is always finite.
fn wishart_eigenvalues(rng: &mut StdRng, df: usize, p: usize) -> Vec<f64> {
    let mut x = nalgebra::DMatrix::<f64>::zeros(p, p);
    for j in 0..p {
        let chi = ChiSquared::new((df - j) as f64).expect("df - j >= 1 by validation");
        x[(j, j)] = chi.sample(rng).sqrt();
    }
    for col in 1..p {
        for row in 0..col {
            x[(row, col)] = StandardNormal.sample(rng);
        }
    }
    let w = x.transpose() * &x;
    let mut eig: Vec<f64> = w.symmetric_eigenvalues().iter().copied().collect();
    eig.sort_by(|a, b| b.total_cmp(a));
    eig
}

fn km_factor(n: usize, p: usize, alpha: f64, coverage: f64, n_mc: usize, seed: u64) -> f64 {
    let n_chunks = n_mc.div_ceil(KM_CHUNK);
    let chi1 = ChiSquared::new(1.0).expect("df = 1 is valid");
    let chunks: Vec<Vec<f64>> = iter_maybe_parallel!(0..n_chunks)
        .map(|k| {
            let mut rng = StdRng::seed_from_u64(seed.wrapping_add(k as u64));
            let len = KM_CHUNK.min(n_mc - k * KM_CHUNK);
            let mut q2 = vec![0.0; p];
            (0..len)
                .map(|_| {
                    for q in q2.iter_mut() {
                        *q = chi1.sample(&mut rng) / n as f64;
                    }
                    let eig = wishart_eigenvalues(&mut rng, n - 1, p);
                    km_statistic(&q2, &eig, n, coverage)
                })
                .collect()
        })
        .collect();
    let mut t: Vec<f64> = chunks.into_iter().flatten().collect();
    quantile_type7(&mut t, 1.0 - alpha)
}

// ─── Closed-form approximations ─────────────────────────────────────────────

fn positive_df(name: &'static str, df: f64) -> Result<f64, FdarError> {
    if df > 0.0 && df.is_finite() {
        Ok(df)
    } else {
        Err(FdarError::InvalidParameter {
            parameter: name,
            message: format!("degrees of freedom must be positive, got {df} (increase n)"),
        })
    }
}

fn closed_form_factor(
    n: usize,
    p: usize,
    alpha: f64,
    coverage: f64,
    method: MvTolMethod,
) -> Result<f64, FdarError> {
    let (nf, pf) = (n as f64, p as f64);
    let nc = ncchi2_quantile(coverage, pf, pf / nf);
    let k = match method {
        MvTolMethod::ArithmeticMean => {
            pf * (nf - 1.0) * nc / chi2_quantile_real(alpha, (nf - 1.0) * pf)
        }
        MvTolMethod::GeometricMean => {
            let shape = positive_df("n/p (GM shape)", pf * (nf - pf) / 2.0)?;
            let g1 = (pf / 2.0) * (1.0 - ((pf - 1.0) * (pf - 2.0)) / (2.0 * nf)).powf(1.0 / pf);
            g1 * (nf - 1.0) * nc / gamma_quantile(alpha, shape)
        }
        MvTolMethod::HarmonicMean => {
            let df = positive_df("n/p (HM df)", (nf - 1.0) * pf - pf * (pf + 1.0) + 2.0)?;
            pf * (nf - 1.0) * nc / chi2_quantile_real(alpha, df)
        }
        MvTolMethod::ModifiedHarmonicMean => {
            positive_df("n/p (MHM: n - p - 2)", nf - pf - 2.0)?;
            let b = (pf * (nf - pf - 1.0) * (nf - pf - 4.0) + 4.0 * (nf - 2.0)) / (nf - 2.0);
            let a = (pf * (b - 2.0)) / (nf - pf - 2.0);
            a * (nf - 1.0) * nc / (pf * chi2_quantile_real(alpha, positive_df("MHM b", b)?))
        }
        MvTolMethod::V11 => (nf - 1.0) * nc / chi2_quantile_real(alpha, nf - pf),
        MvTolMethod::HarmonicMeanV11 => {
            positive_df("n/p (HM.V11: n - p - 2)", nf - pf - 2.0)?;
            let e = (4.0 * pf * (nf - pf - 1.0) * (nf - pf) - 12.0 * (pf - 1.0) * (nf - pf - 2.0))
                / (3.0 * (nf - 2.0) + pf * (nf - pf - 1.0));
            let d = (e - 2.0) / (nf - pf - 2.0);
            d * (nf - 1.0) * nc / chi2_quantile_real(alpha, positive_df("HM.V11 e", e)?)
        }
        MvTolMethod::KrishnamoorthyMondal => unreachable!("handled by the caller"),
    };
    Ok(k)
}

// ─── Distribution helpers (real degrees of freedom) ─────────────────────────

/// Gamma(shape, 1) density.
fn gamma_pdf(x: f64, shape: f64) -> f64 {
    ((shape - 1.0) * x.ln() - x - ln_gamma(shape)).exp()
}

/// Quantile of Gamma(`shape`, rate 1) (R `qgamma(p, shape)`): safeguarded
/// Newton iteration on the regularised incomplete gamma function inside a
/// shrinking bisection bracket.
pub(crate) fn gamma_quantile(p: f64, shape: f64) -> f64 {
    // Wilson–Hilferty start on the χ²_{2·shape} scale.
    let z = normal_quantile(p);
    let df = 2.0 * shape;
    let r = 2.0 / (9.0 * df);
    let mut x = (0.5 * df * (1.0 - r + z * r.sqrt()).powi(3)).max(1e-3 * shape.min(1.0));
    let (mut lo, mut hi) = (0.0, f64::INFINITY);
    for _ in 0..200 {
        let f = reg_gamma_p(shape, x) - p;
        if f < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        let pdf = gamma_pdf(x, shape);
        let mut next = if pdf > 0.0 { x - f / pdf } else { f64::NAN };
        if !(next > lo && next < hi) {
            next = if hi.is_finite() {
                0.5 * (lo + hi)
            } else {
                2.0 * x.max(1.0)
            };
        }
        if (next - x).abs() <= 1e-15 * x.abs() {
            return next;
        }
        x = next;
    }
    x
}

/// Quantile of χ² with real `df > 0` (R `qchisq(p, df)`).
pub(crate) fn chi2_quantile_real(p: f64, df: f64) -> f64 {
    2.0 * gamma_quantile(p, df / 2.0)
}

/// Noncentral χ²(`df`, `ncp`) CDF as a Poisson(`ncp/2`) mixture of central
/// χ²(`df + 2j`) CDFs.
pub(crate) fn ncchi2_cdf(x: f64, df: f64, ncp: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let lam = ncp / 2.0;
    let j_max = (lam + 12.0 * lam.sqrt() + 60.0).ceil() as usize;
    let mut log_w = -lam; // log Poisson weight at j = 0
    let mut sum = 0.0;
    for j in 0..=j_max {
        if j > 0 {
            log_w += lam.ln() - (j as f64).ln();
        }
        let w = log_w.exp();
        sum += w * reg_gamma_p(df / 2.0 + j as f64, x / 2.0);
        if j as f64 > lam && w < 1e-18 {
            break;
        }
    }
    sum
}

/// Noncentral χ² quantile (R `qchisq(p, df, ncp)`) by bisection on
/// [`ncchi2_cdf`] to full double precision.
pub(crate) fn ncchi2_quantile(p: f64, df: f64, ncp: f64) -> f64 {
    let (mut lo, mut hi) = (0.0, (df + ncp).max(1.0));
    while ncchi2_cdf(hi, df, ncp) < p {
        lo = hi;
        hi *= 2.0;
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if ncchi2_cdf(mid, df, ncp) < p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Approximate standard normal quantile (Abramowitz–Stegun 26.2.23) — only
/// used as a Newton starting point.
fn normal_quantile(p: f64) -> f64 {
    super::helpers::normal_quantile(p)
}
