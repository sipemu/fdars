use super::fpca::{fpca_tolerance_band_with_argvals, fpca_tolerance_band_with_model};
use super::helpers::valid_band_params;
use super::warp_envelope::{draw_model_warps, warp_envelope};
use super::{
    BandType, ElasticToleranceBandResult, ElasticToleranceConfig, PhaseToleranceBand, ToleranceBand,
};
use crate::alignment::KarcherMeanResult;
use crate::elastic_fpca::{
    shooting_vectors_from_psis, sphere_karcher_mean, warps_to_normalized_psi,
};
use crate::error::FdarError;
use crate::matrix::FdMatrix;

// ─── Validation Helper ─────────────────────────────────────────────────────

/// Validate common elastic tolerance band inputs.
fn validate_elastic_inputs(
    data: &FdMatrix,
    argvals: &[f64],
    ncomp: usize,
    nb: usize,
    coverage: f64,
    max_iter: usize,
) -> Result<(usize, usize), FdarError> {
    let (n, m) = data.shape();
    if n < 3 || m == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "at least 3 rows and 1 column".to_string(),
            actual: format!("{n} x {m}"),
        });
    }
    if argvals.len() != m {
        return Err(FdarError::InvalidDimension {
            parameter: "argvals",
            expected: format!("length {m} (matching data columns)"),
            actual: format!("length {}", argvals.len()),
        });
    }
    if !valid_band_params(n, m, ncomp, nb, coverage) {
        return Err(FdarError::InvalidParameter {
            parameter: "ncomp/nb/coverage",
            message: "ncomp and nb must be >= 1, coverage must be in (0, 1)".to_string(),
        });
    }
    if max_iter == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "max_iter",
            message: "must be >= 1".to_string(),
        });
    }
    Ok((n, m))
}

// ─── Elastic Tolerance Band (amplitude only) ───────────────────────────────

/// Compute a tolerance band in the elastic (aligned) space.
///
/// First computes the Karcher mean to align all curves, then applies the
/// FPCA tolerance band on the aligned data. This separates amplitude
/// variability from phase variability, giving bands that reflect shape
/// variation without contamination from timing differences.
///
/// # Relation to fdasrvf `pcaTB` (GH #87)
///
/// This is **not** a port of fdasrvf's `pcaTB(f, time, m, B, a, p)`; the two
/// share only the alignment step and estimate different objects
/// (verified against fdasrvf 2.6.0 / tolerance 3.0.0):
///
/// | step | fdasrvf `pcaTB` | `elastic_tolerance_band` |
/// |---|---|---|
/// | alignment | `time_warping(f, time)` (DP, λ = 0, centred warps) | [`karcher_mean`](crate::alignment::karcher_mean)`(data, argvals, max_iter, 1e-4, 0.0)` — a port of `time_warping` |
/// | FPCA | `jointFPCA(…, m)`: joint SRSF + phase-shooting-vector PCA | plain FPCA of the aligned curves `fᵢ∘γᵢ` (amplitude only) |
/// | output | `mvtol.region(coef, alpha = a, P = p, B)`: a scalar factor `k` defining the hyper-ellipsoid `(c − c̄)ᵀ S⁻¹ (c − c̄) ≤ k` in the joint PC-score space, with content `p` at confidence `1 − a` (Krishnamoorthy–Mondal Monte Carlo) | a band `lower(t) ≤ f(t) ≤ upper(t)` over the domain, from a Gaussian parametric bootstrap of the amplitude PC scores |
///
/// Consequently only the alignment stage is numerically comparable. Golden
/// tests pin it: when fdasrvf's aligned curves are fed in, the band `center`
/// equals their cross-sectional mean exactly; running the full fdars pipeline
/// on the same seeded data, the band centre agrees with `time_warping`'s
/// aligned mean to about 2 % (relative L2; the unaligned mean is 34 % off).
/// The residual is the DP discretisation: the classic fdars engine uses a
/// 7-neighbourhood piecewise-constant edge cost, fdasrvf 2.6.0 a
/// 10-neighbourhood exact piecewise-linear one, so individual warps differ
/// at grid level.
/// The band's `coverage` is a heuristic per-point (or sup-norm) coverage of the
/// bootstrap model, not a `(p, 1 − a)` tolerance-region guarantee; the
/// numbers are not interchangeable with `pcaTB`'s factor. For a
/// joint amplitude-plus-phase analysis use
/// [`elastic_tolerance_band_with_config`] (separate amplitude and phase bands)
/// or [`elastic_pca_tolerance_region`](super::elastic_pca_tolerance_region),
/// the `pcaTB` port (GH #98: joint FPCA scores + `mvtol.region` factor).
///
/// # Arguments
/// * `data` — Functional data matrix (n x m)
/// * `argvals` — Evaluation points (length m)
/// * `ncomp` — Number of principal components to retain
/// * `nb` — Number of bootstrap replicates
/// * `coverage` — Target coverage probability (e.g., 0.95)
/// * `band_type` — [`BandType::Pointwise`] or [`BandType::Simultaneous`]
/// * `max_iter` — Maximum iterations for Karcher mean convergence
/// * `seed` — Random seed for reproducibility
///
/// # Returns
/// `Ok(ToleranceBand)` in the aligned space, or `Err(FdarError)` if inputs are invalid
/// or the underlying FPCA fails.
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has fewer than 3 rows,
/// zero columns, or if `argvals` length does not match the number of columns.
/// Returns [`FdarError::InvalidParameter`] if `ncomp` is zero, `nb` is zero,
/// `coverage` is not in the open interval (0, 1), or `max_iter` is zero.
/// Returns [`FdarError::ComputationFailed`] if the underlying FPCA on the
/// aligned data fails.
///
/// # Examples
///
/// ```
/// use fdars_core::simulation::{sim_fundata, EFunType, EValType};
/// use fdars_core::tolerance::{elastic_tolerance_band, BandType};
///
/// let t: Vec<f64> = (0..50).map(|i| i as f64 / 49.0).collect();
/// let data = sim_fundata(30, &t, 5, EFunType::Fourier, EValType::Exponential, Some(42));
///
/// let band = elastic_tolerance_band(&data, &t, 3, 100, 0.95, BandType::Pointwise, 10, 42).unwrap();
/// assert!(band.lower.iter().zip(band.upper.iter()).all(|(l, u)| l < u));
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn elastic_tolerance_band(
    data: &FdMatrix,
    argvals: &[f64],
    ncomp: usize,
    nb: usize,
    coverage: f64,
    band_type: BandType,
    max_iter: usize,
    seed: u64,
) -> Result<ToleranceBand, FdarError> {
    validate_elastic_inputs(data, argvals, ncomp, nb, coverage, max_iter)?;

    // Step 1: Karcher mean -> aligned data
    let karcher = crate::alignment::karcher_mean(data, argvals, max_iter, 1e-4, 0.0);

    // Step 2: FPCA tolerance band on aligned data
    fpca_tolerance_band_with_argvals(
        &karcher.aligned_data,
        argvals,
        ncomp,
        nb,
        coverage,
        band_type,
        seed,
    )
}

// ─── Phase Tolerance Band ──────────────────────────────────────────────────

/// Compute phase band from pre-computed Karcher mean result.
///
/// The tangent-space FPCA band is kept as `tangent_band`; the warp bounds are
/// a γ-space envelope of warps drawn from the same tangent FPCA model (see
/// [`super::warp_envelope`]), not the images of the tangent boundary vectors
/// `c ± h`, which cross and do not bound the warps (GH #109).
pub(super) fn phase_band_from_karcher(
    karcher: &KarcherMeanResult,
    argvals: &[f64],
    ncomp: usize,
    nb: usize,
    coverage: f64,
    band_type: BandType,
    seed: u64,
) -> Result<PhaseToleranceBand, FdarError> {
    let m = argvals.len();
    let n = karcher.gammas.nrows();
    let time: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();

    // Step 1: Convert warps γ → ψ = √γ' (normalized to Hilbert sphere)
    let psis = warps_to_normalized_psi(&karcher.gammas, argvals);

    // Step 2: Karcher mean of ψ vectors on the sphere
    let mu_psi = sphere_karcher_mean(&psis, &time, 20);

    // Step 3: Shooting vectors (tangent space at mu_psi)
    let shooting = shooting_vectors_from_psis(&psis, &mu_psi, &time);

    // Step 4: FPCA tolerance band in tangent space (+ its Gaussian score model)
    let (tangent_band, model) =
        fpca_tolerance_band_with_model(&shooting, &time, ncomp, nb, coverage, band_type, seed)?;

    // Step 5: Draw tangent vectors from the model, map each to a warp, and
    // take the pointwise / simultaneous envelope of the warps in γ-space.
    let draws = draw_model_warps(&model, &mu_psi, &time, argvals, n, nb, seed);
    let (gamma_lower, gamma_upper) = warp_envelope(&draws, coverage, band_type);

    // Center gamma is the identity warp
    let gamma_center = argvals.to_vec();

    Ok(PhaseToleranceBand {
        gamma_lower,
        gamma_upper,
        gamma_center,
        tangent_band,
    })
}

/// Compute a phase tolerance band on warping functions.
///
/// Characterizes acceptable timing (phase) variation. The warping functions
/// γᵢ of a Karcher-mean alignment are mapped to the Hilbert sphere
/// (ψ = √γ'), projected onto the tangent space at the sphere's Karcher mean
/// (shooting vectors), and modelled there by FPCA with Gaussian scores
/// (the same model as [`fpca_tolerance_band`](super::fpca_tolerance_band), returned as `tangent_band`).
///
/// The warp bounds are formed **in γ-space**: warps are drawn from the
/// tangent model in `nb` parametric-bootstrap replicates (each replicate
/// re-estimates the score means/SDs from `n` simulated scores, then draws up
/// to `n` warps; at most 20 000 in total), each mapped back through the
/// exponential map and `γ = ∫ψ²`, and the band is an envelope of pointwise
/// order statistics of these draws:
///
/// * [`BandType::Pointwise`] — per `t`, the central `coverage` fraction of the
///   draws (empirical `(1 − coverage)/2` and `(1 + coverage)/2` quantiles);
/// * [`BandType::Simultaneous`] — the extreme-rank global envelope
///   (Myllymäki et al. 2017), the narrowest order-statistic envelope that
///   contains at least a `coverage` fraction of the draws entirely.
///
/// Both bounds are therefore warps (non-decreasing, endpoints fixed at the
/// domain ends) and `gamma_lower ≤ gamma_upper` everywhere. The coverage is
/// predictive coverage under the fitted tangent model (truncated to `ncomp`
/// components, Gaussian scores, score parameters estimated from `n` warps);
/// it is not a `(content, confidence)` tolerance guarantee.
///
/// Up to fdars 0.49.1 the two tangent boundary vectors `center ± half_width`
/// were mapped to γ directly. That map is non-linear and non-local, so the
/// resulting curves crossed and covered the warps far below the nominal level
/// (GH #109).
///
/// # Relation to fdasrvf
///
/// fdasrvf (2.5.0) has no γ-space phase tolerance band. Its phase boxplot
/// (`boxplot(<fdawarp>, variability_type = "phase")`) reports individual
/// observed warps chosen by geodesic distance to the median warp; the band
/// here is instead an envelope of model draws, calibrated in γ-space.
///
/// # Arguments
/// * `data` — Functional data matrix (n x m)
/// * `argvals` — Evaluation points (length m)
/// * `ncomp` — Number of principal components for phase variation
/// * `nb` — Number of bootstrap replicates
/// * `coverage` — Target coverage probability (e.g., 0.95)
/// * `band_type` — [`BandType::Pointwise`] or [`BandType::Simultaneous`]
/// * `max_iter` — Maximum iterations for Karcher mean convergence
/// * `seed` — Random seed for reproducibility
///
/// # Returns
/// A [`PhaseToleranceBand`] with lower/upper warping function bounds (a
/// γ-space envelope, see above), the identity as centre, and the
/// tangent-space band.
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has fewer than 3 rows,
/// zero columns, or if `argvals` length does not match the number of columns.
/// Returns [`FdarError::InvalidParameter`] if `ncomp` is zero, `nb` is zero,
/// `coverage` is not in the open interval (0, 1), or `max_iter` is zero.
/// Returns [`FdarError::ComputationFailed`] if the underlying FPCA fails.
///
/// # Examples
///
/// ```
/// use fdars_core::simulation::{sim_fundata, EFunType, EValType};
/// use fdars_core::tolerance::{phase_tolerance_band, BandType};
///
/// let t: Vec<f64> = (0..50).map(|i| i as f64 / 49.0).collect();
/// let data = sim_fundata(30, &t, 5, EFunType::Fourier, EValType::Exponential, Some(42));
///
/// let phase = phase_tolerance_band(&data, &t, 3, 100, 0.95, BandType::Pointwise, 10, 42).unwrap();
/// // Phase bounds fix the domain endpoints
/// assert!((phase.gamma_lower[0] - t[0]).abs() < 1e-10);
/// assert!((phase.gamma_upper[49] - t[49]).abs() < 1e-10);
/// // ... and are ordered, non-decreasing warps
/// assert!(phase.gamma_lower.iter().zip(&phase.gamma_upper).all(|(l, u)| l <= u));
/// assert!(phase.gamma_lower.windows(2).all(|w| w[0] <= w[1]));
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn phase_tolerance_band(
    data: &FdMatrix,
    argvals: &[f64],
    ncomp: usize,
    nb: usize,
    coverage: f64,
    band_type: BandType,
    max_iter: usize,
    seed: u64,
) -> Result<PhaseToleranceBand, FdarError> {
    validate_elastic_inputs(data, argvals, ncomp, nb, coverage, max_iter)?;

    let karcher = crate::alignment::karcher_mean(data, argvals, max_iter, 1e-4, 0.0);
    phase_band_from_karcher(&karcher, argvals, ncomp, nb, coverage, band_type, seed)
}

// ─── Joint Elastic Tolerance Band ──────────────────────────────────────────

/// Compute joint amplitude and phase elastic tolerance bands.
///
/// Runs a single Karcher mean alignment and then computes both:
/// - An **amplitude band** on the aligned curves (shape variation)
/// - A **phase band** on the warping functions (timing variation), built
///   exactly as in [`phase_tolerance_band`] (γ-space envelope of warps drawn
///   from the tangent-space FPCA model)
///
/// This is more efficient than calling [`elastic_tolerance_band`] and
/// [`phase_tolerance_band`] separately, since the Karcher mean is computed once.
///
/// # Arguments
/// * `data` — Functional data matrix (n x m)
/// * `argvals` — Evaluation points (length m)
/// * `config` — [`ElasticToleranceConfig`] with all parameters
///
/// # Returns
/// An [`ElasticToleranceBandResult`] containing both amplitude and phase bands.
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has fewer than 3 rows,
/// zero columns, or if `argvals` length does not match the number of columns.
/// Returns [`FdarError::InvalidParameter`] if `ncomp_amplitude` or `ncomp_phase`
/// is zero, `nb` is zero, `coverage` is not in (0, 1), or `max_iter` is zero.
/// Returns [`FdarError::ComputationFailed`] if the underlying FPCA fails.
///
/// # Examples
///
/// ```
/// use fdars_core::simulation::{sim_fundata, EFunType, EValType};
/// use fdars_core::tolerance::{elastic_tolerance_band_with_config, ElasticToleranceConfig};
///
/// let t: Vec<f64> = (0..50).map(|i| i as f64 / 49.0).collect();
/// let data = sim_fundata(30, &t, 5, EFunType::Fourier, EValType::Exponential, Some(42));
///
/// let result = elastic_tolerance_band_with_config(&data, &t, &ElasticToleranceConfig::default()).unwrap();
/// assert_eq!(result.amplitude.lower.len(), 50);
/// assert_eq!(result.phase.gamma_lower.len(), 50);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn elastic_tolerance_band_with_config(
    data: &FdMatrix,
    argvals: &[f64],
    config: &ElasticToleranceConfig,
) -> Result<ElasticToleranceBandResult, FdarError> {
    // Validate for amplitude
    validate_elastic_inputs(
        data,
        argvals,
        config.ncomp_amplitude,
        config.nb,
        config.coverage,
        config.max_iter,
    )?;
    // Also validate phase ncomp
    if config.ncomp_phase == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "ncomp_phase",
            message: "must be >= 1".to_string(),
        });
    }

    // Single Karcher mean computation shared by both bands
    let karcher = crate::alignment::karcher_mean(data, argvals, config.max_iter, config.tol, 0.0);

    // Amplitude band on aligned data
    let amplitude = fpca_tolerance_band_with_argvals(
        &karcher.aligned_data,
        argvals,
        config.ncomp_amplitude,
        config.nb,
        config.coverage,
        config.band_type,
        config.seed,
    )?;

    // Phase band on warping functions
    let phase = phase_band_from_karcher(
        &karcher,
        argvals,
        config.ncomp_phase,
        config.nb,
        config.coverage,
        config.band_type,
        config.seed,
    )?;

    Ok(ElasticToleranceBandResult { amplitude, phase })
}
