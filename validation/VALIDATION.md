# Validation Report

Numerical accuracy of `fdars-core` is validated against reference implementations
in **R** (primary) and **Python** (Soft-DTW, TSRVF, Landmark Registration).
Every reference value is generated with fixed random seeds and stored as JSON
fixtures so that validation is fully reproducible.

## Architecture

| Component | Path | Purpose |
|-----------|------|---------|
| R reference scripts | `validation/R/validate_*.R` | Generate expected values with `set.seed(123)` |
| Python reference script | `validation/generate_new_features.py` | Soft-DTW (tslearn), TSRVF (fdasrsf), Landmark (scipy) |
| Test data | `validation/data/*.json` | Shared input curves (50 x 101 grid, seasonal, irregular, etc.) |
| Expected values | `validation/expected/*.json` | Reference outputs from R / Python |
| Rust integration tests | `fdars-core/tests/validate_against_r.rs` | 153 tests comparing Rust ↔ R/Python |
| Rust module tests | `fdars-core/tests/validate_new_modules.rs` | 42 tests (property + fixture) for newer modules |

## Reference Packages

### R

| Package | Used For |
|---------|----------|
| **fda.usc** | Depth (FM, modal, FSD, KFSD), Lp distances, Fourier/hshift semimetric, FPCA, smoothing, classification |
| **fdasrvf** (2.6.0) | SRSF transform, elastic alignment, Karcher mean, elastic distance, elastic tolerance bands, elastic FPCA, elastic PCR, elastic changepoint |
| **roahd** | Band depth (BD), modified band depth (MBD), modified epigraph index (MEI) |
| **fda** | Fourier & B-spline basis, eigenfunction reference |
| **KernSmooth** | Nadaraya-Watson, local linear/polynomial smoothing, Degras SCB |
| **dtw** | Dynamic Time Warping distances |
| **Rssa** | Singular Spectrum Analysis (SSA) reconstruction |
| **lomb** | Lomb-Scargle periodogram (optional) |
| **pracma** | Peak detection (`findpeaks`) |
| **stats** | Linear/polynomial detrend, LOESS, STL, ACF, spectrum, decompose |
| **cluster** | Silhouette score |
| **fpc** | Calinski-Harabasz index |
| **mclust** | GMM clustering (Mclust) |
| **lme4** | Functional mixed models (lmer / REML) |
| **class** | k-NN classification |

### Python

| Package | Used For |
|---------|----------|
| **tslearn** | Soft-DTW distance, divergence, barycenter |
| **fdasrsf** | TSRVF sphere geometry, tangent vector transport |
| **scipy** | PCHIP monotone interpolation for landmark registration |

## Test Coverage Summary

**195 total tests** (153 in `validate_against_r.rs` + 42 in `validate_new_modules.rs`).
All 195 tests pass. Observed errors are measured from the most recent test run.

| Category | Tests | Tolerance | Observed Error | Reference |
|----------|------:|-----------|----------------|-----------|
| Functional Data (mean, center, norm) | 6 | 1e-12 – 1e-2 | ≤ 5.55e-16 abs | fda.usc |
| Depth Measures (FM, BD, MBD, MEI, modal, FSD, KFSD, RP, RT) | 12 | 1e-6, ρ ≥ 0.97 | ≤ 1e-6 abs, ρ ≥ 0.97 | fda.usc, roahd |
| Basis Expansion (B-spline, Fourier, P-spline, difference matrix) | 10 | 1e-15 – 0.1 | ≤ 4.94e-15 abs | fda, fda.usc |
| Metrics: Lp distances | 4 | 1e-2 – 0.05 | ≤ 1e-2 abs | fda.usc |
| Metrics: DTW | 3 | 0.1 – 10x | order-of-magnitude | dtw |
| Metrics: Fourier & hshift semimetric | 4 | rank ρ > 0.97 | ρ ≥ 0.98 | fda.usc |
| Metrics: Hausdorff | 3 | rank ρ > 0.97 | ρ ≥ 0.98 | manual sup-norm |
| Metrics: Soft-DTW | 9 | 1e-6 rel | ≤ 2.21e-15 rel | tslearn (Python) |
| Smoothing (NW, local linear, local polynomial, KNN, NW matrix) | 5 | 1e-6 | ≤ 1e-6 abs | exact NW/LL/LP |
| Detrending (linear, polynomial, LOESS, differencing) | 6 | 1e-6 – rank ρ > 0.97 | ≤ 6.66e-15 abs | stats |
| Decomposition (STL, additive, multiplicative) | 5 | 1e-10 – 1e-3 | ≤ 2.22e-16 abs | stats |
| Seasonal (FFT period, Lomb-Scargle, SSA, Hilbert, peaks, strength) | 7 | 0.05 rel – rank | ≤ 1.22e-15 abs, ρ = 1.00 | stats, Rssa, pracma |
| Elastic Alignment (SRSF, pair align, distance matrix) | 6 | 1e-12 abs – 1e-10 rel (default DP = 2.6.0 DP); 0.03 round-trip | ≤ 5.6e-15 abs, ≤ 3.4e-15 rel | fdasrvf 2.6.0 |
| Karcher Mean | 1 | ρ > 0.995, L2 < 0.05 | ρ = 0.9993, L2 = 0.016 | fdasrvf 2.6.0 |
| Elastic Decomposition & Cross Distance | 2 | 1e-10 rel (amplitude, cross); 0.05 abs (FR phase) | ≤ 3.4e-15 rel; phase 0.017 | fdasrvf 2.6.0 |
| Landmark Registration | 4 | 0.01 – 0.02 | ≤ 0.02 abs | scipy PCHIP |
| TSRVF (sphere geometry, transport, smoothing) | 6 | 1e-10 – 1e-6 rel | ≤ 2.00e-15 abs | fdasrsf (Python) |
| Tolerance Bands (FPCA, Degras SCB, conformal, elastic) | 7 | 1e-6 – order-of-magnitude | ρ ≥ 0.99 | fda.usc, KernSmooth, fdasrvf |
| Equivalence Testing | 3 | 1e-10 – 0.5 rel | ≤ 5.55e-16 abs | custom |
| Streaming Depth | 5 | 0.15 – rank ρ > 0.97 | ρ = 1.00 | property-based |
| Outlier Detection | 3 | 1e-12 | exact | property-based |
| Clustering (k-means, fuzzy c-means, silhouette, CH) | 6 | 0.01 rel | ≤ 0.01 rel | cluster, fpc |
| Regression (FPCA/SVD, ridge, PLS) | 3 | 1e-6 – 0.5 | ≤ 5.82e-6 abs (R²) | fda.usc, pls |
| Simulation (eigenfunctions, eigenvalues, KL, fundata) | 11 | 1e-15 – 0.1 | ≤ 0.00 (exact) | fda |
| Integration & Inner Products | 4 | 1e-15 – 1e-6 | ≤ 1e-6 abs | Simpson's 1/3 |
| Irregular FData (integrate, norm, mean, interpolate, distance) | 5 | 1e-4 – rank ρ > 0.9 | ≤ 1.11e-16 abs, ρ = 0.99 | manual R |
| Scalar-on-Function Regression | 3 | 0.01 – 0.3 | ≤ 1.77e-3 abs | fda.usc |
| Function-on-Scalar Regression (FOSR, FANOVA) | 6 | 1e-8 – ρ > 0.8 | ≤ 9.74e-5 rel | property-based |
| GMM Clustering | 10 | 1e-10 – 0.05 | 0.00 (exact match) | mclust |
| Classification (LDA, k-NN, DD) | 3 | 0.05 – 0.1 | 0.00 (exact match) | fda.usc, class |
| Functional Mixed Models (FAMM) | 4 | σ² ratios, R² > 0.9 | σ² rel ≤ 0.14 | lme4 |
| **Total** | **195** | | **all pass** | |

## Tolerance Explanations

### Tight (1e-15 – 1e-6) — Closed-form / deterministic

Functions with analytical solutions or identical algorithms produce near-identical
results between R and Rust. Examples: eigenvalues, difference matrices, mean/center
computations, band/modified band depth, inner products (Simpson's 1/3),
Nadaraya-Watson & local linear/polynomial (exact kernel weights), Fraiman-Muniz depth,
modified epigraph index.

### Moderate (1e-3 – 0.01) — Minor implementation differences

Algorithms agree conceptually but differ in numerical details:

- **Lp norms/distances**: R's `fda.usc` uses its own integration weights internally;
  Rust uses Simpson's 1/3. Differences ≤ 1%.
- **SRSF gradient**: Rust uses 5-point central differences (O(h⁴)); R uses `gradient()`.
- **Elastic alignment**: since GH #102 fdars' default DP is fdasrvf 2.6.0's
  (`nbhd_dim = 10`, piecewise-linear cost) and matches it to round-off; the
  classic pre-2.5.1 engine is `WarpOptimConfig::legacy()` (see "fdasrvf 2.6.0
  references" below).
- **FSD/KFSD depth**: Different L2 norm computation between Rust (Simpson's weights)
  and R (`fda.usc`); validated by rank correlation (ρ ≥ 0.97).

### Loose (rank correlation only) — Algorithmic differences

Some functions use fundamentally different algorithms or depend on RNG:

- **Random depth** (projection, Tukey): Seeded RNG with ≥1000 projections ensures
  stable rankings. Validated via rank correlation (ρ ≥ 0.97).
- **Modal depth**: Different kernel choices between R and Rust; validated by
  rank correlation (ρ ≥ 0.97).
- **LOESS detrend**: Both Rust and R now use tri-cube kernel with local polynomial.
- **Hausdorff distance**: R computes pointwise sup-norm max|f₁(t)−f₂(t)|; Rust
  computes 2D Hausdorff on (t, f(t)) point sets. Rank validated (ρ ≥ 0.97).
- **DTW**: Step pattern differences (symmetric2 vs custom) produce distances that
  agree to within an order of magnitude.
- **Bootstrap quantities** (Degras critical values, conformal quantiles): PRNG-dependent;
  validated by order-of-magnitude agreement.
- **Irregular mean**: R uses linear interpolation to common grid then averages; Rust
  uses kernel smoothing. Shape correlation validated (ρ ≥ 0.97).

## Known Convention Differences

| Convention | Rust | R | Impact |
|------------|------|---|--------|
| Integration | Simpson's 1/3 | Simpson's 1/3 | < 1e-6 on inner products |
| SRSF gradient | 5-point central difference O(h⁴) | `gradient()` | < 1e-4 on SRSF |
| Fourier basis | Standard normalization | √2 scaling on non-constant terms | Corrected in test |
| FPCA scores | Unscaled | Scaled by √eigenvalue (in some packages) | Compared as absolute values |
| Eigenvalue indexing | exp(−k), k = 0, 1, ... | exp(−(k−1)), k = 1, 2, ... | Offset corrected |
| Karcher mean | DP + post-smoothing | fdasrvf `time_warping` | Shape correlation, not pointwise |
| SRSF derivative | Central differences (= fdasrvf `gradient()`) | fdasrvf ≥ 2.5.1 `f_to_srvf`: cubic-spline derivative | Goldens use the `gradient()` convention |
| Default DP | `nbhd_dim = 10`, piecewise-linear cost (since GH #102; legacy: `nbhd_dim = 7`, piecewise-constant) | fdasrvf ≥ 2.5.1: DPQ2, `nbhd_dim = 10`, linear SRSF | Identical (round-off) |
| ψ = √γ' stencil | 5-point | Central differences | 0.017 on Fisher-Rao phase distance |
| Hausdorff distance | 2D point-set metric | 1D sup-norm | Different metrics; rank validated |
| Random depth | Seeded `StdRng` (ChaCha) | R's Mersenne Twister | Rank correlation (ρ ≥ 0.97) |
| LOESS kernel | Tri-cube | Tri-cube | Matching |
| Smoothing R scripts | Exact kernel weights | Exact kernel weights | ≤ 1e-6 |
| MEI comparison | `xi <= xj` | `roahd::MEI` (`<=`) | Exact match |
| Variance divisor | n−1 (Bessel) | n−1 (R's `sd()`) | Matching |
| FAMM REML divisor | n−p | n−p (lmer) | Matching |

## Observed Results (Detailed)

Measured from the most recent test run across 153 integration tests.
For array-valued metrics, the maximum error across all elements is reported.

### Exact or Near-Exact Agreement (error < 1e-6)

These functions produce bit-identical or near-identical results between Rust and R,
thanks to matching algorithms (Simpson's 1/3 integration, exact kernel weights,
5-point gradient stencil, matching MEI comparison).

| Metric | Max Observed Error | Tolerance |
|--------|-------------------:|----------:|
| `fdata_mean` | 3.33e-16 | 1e-10 |
| `fdata_center` | 5.55e-16 | 1e-10 |
| `band_depth` | 0.00 | 1e-6 |
| `modified_band_depth` | 1.11e-16 | 1e-6 |
| `fraiman_muniz` | < 1e-6 | 1e-6 |
| `modified_epigraph` | < 1e-6 | 1e-6 |
| `inner_product_12` | < 1e-6 | 1e-6 |
| `inner_product_matrix` | < 1e-6 | 1e-6 |
| `nadaraya_watson` | < 1e-6 | 1e-6 |
| `local_linear` | < 1e-6 | 1e-6 |
| `simpsons_weights` | < 1e-15 | 1e-14 |
| `fourier_matrix` | 4.94e-15 | 1e-6 |
| `fpca_center` | 3.33e-16 | 1e-6 |
| `fpca_mean` | 8.33e-17 | 1e-8 |
| `diff_matrix_order1` | 0.00 | 1e-15 |
| `diff_matrix_order2` | 0.00 | 1e-15 |
| `sphere_theta` | 5.27e-16 | 1e-10 |
| `tangent_vector` (max) | 2.00e-15 | 1e-6 |
| `soft_dtw distance` | 0.00 rel | 1e-6 |

### Close Agreement (error 1e-3 – 1e-2)

Minor numerical differences from R packages using their own internal integration.

| Metric | Max Observed Error | Tolerance |
|--------|-------------------:|----------:|
| `l2_norms` | ~1e-3 abs | 1e-2 |
| `lp_l2_distance` | ~1e-3 abs | 1e-2 |
| `calinski_harabasz` | ~7e-3 rel | 1e-2 |
| `silhouette` | ~1e-3 rel | 1e-2 |

### Rank Correlation Comparisons

For algorithms with fundamentally different implementations (different PRNG,
kernel, or metric definition), rank correlation validates that orderings agree.
Default threshold tightened from ρ > 0.9 to ρ > 0.97.

| Metric | Observed ρ | Threshold |
|--------|----------:|----------:|
| `hshift_semimetric` | 1.0000 | 0.97 |
| `ssa_component_1_2` | 1.0000 | 0.97 |
| `streaming_vs_batch_mbd` | 1.0000 | 0.97 |
| `conformal_center` | 0.9998 | 0.97 |
| `modal_depth_ranking` | 0.9995 | 0.97 |
| `functional_spatial` | ≥ 0.97 | 0.97 |
| `kernel_functional_spatial` | ≥ 0.97 | 0.97 |
| `rp_vs_fm_depth` | ≥ 0.97 | 0.97 |
| `elastic_tolerance_center` | 0.9947 | 0.97 |
| `degras_center_shape` | ≥ 0.97 | 0.97 |
| `fourier_semimetric` | 0.9829 | 0.97 |
| `hausdorff_rank_order` | ≥ 0.97 | 0.97 |

### Classification & Clustering (Exact Agreement)

| Metric | Rust | R | Difference |
|--------|-----:|--:|----------:|
| `GMM accuracy` | 1.00 | 1.00 | 0.00 |
| `GMM weights` (sorted) | exact | exact | 0.00 |
| `LDA accuracy` | 1.00 | 1.00 | 0.00 |
| `k-NN accuracy` | 1.00 | 1.00 | 0.00 |
| `DD accuracy` | 1.00 | 1.00 | 0.00 |

### FAMM Variance Components

| Metric | Observed Rel. Error | Tolerance |
|--------|-------------------:|----------:|
| `sigma2_u` (max component) | EM vs REML gap | 3.0 |

## fdasrvf 2.6.0 references (GH #93)

The fdasrvf-backed expected values (`alignment_expected.json`, `elastic_fpca.json`,
`elastic_regression.json`, `elastic_changepoint.json`, the `elastic_tolerance` block of
`tolerance_expected.json`) were regenerated with **fdasrvf 2.6.0** (R 4.6.1). Every
regenerated file carries a `_meta` block with the R and package versions
(`pkg_versions()` in `R/helpers.R`). The previous values came from an unrecorded
fdasrvf older than 2.5.0: fdasrvf 2.5.0 reproduces their SRSF / pairwise-alignment
values bit-for-bit but not their `time_warping` results.

### What changed in fdasrvf (2.5.1+) and how the goldens handle it

- `f_to_srvf` now differentiates with a cubic-spline derivative. fdars (like the
  old fdasrvf, and fdasrvf's still-exported `gradient()`) uses central differences.
  On `alignment_30x51` the two SRSFs differ by up to 0.58 (relative L2 0.067),
  mostly near kinks of the noisy curves. The alignment goldens therefore build the
  SRSF with `fdasrvf:::gradient()`; the plain `f_to_srvf` values are kept in the
  `fdasrvf_api` block for reference and are not asserted.
- `optimum.reparam` now runs DPQ2 with `nbhd_dim = 10` and linearly interpolated
  SRSFs. The fdars configuration `WarpOptimConfig { nbhd_dim: 10, dp_cost:
  DpEdgeCost::PiecewiseLinear, .. }` reproduces fdasrvf 2.6.0's warps exactly (max
  |Δγ| = 2.2e-16 over all 30 ordered pairs of the first six curves). Since GH #102
  this is fdars' **default** DP, so the parity checks run on the plain functions
  (`elastic_align_pair`, `elastic_distance`, the distance matrices, the
  decomposition). The classic engine (`nbhd_dim = 7`, piecewise-constant cost) is
  `WarpOptimConfig::legacy()`.
- The R distance helper used to integrate with trapezoidal weights, while fdars uses
  Simpson's 1/3. That alone accounted for the previous 8.5 % gap on
  `elastic_distance_01`. The helper now uses Simpson weights.

### Tolerances before → after

| Test | Quantity | Before | After | Observed (2.6.0) |
|------|----------|-------:|------:|-----------------:|
| `test_alignment_srsf_transform` | SRSF rows 0, 1 (abs) | 0.05 | 1e-12 | 5.6e-15 |
| `test_alignment_srsf_roundtrip` | vs `srvf_to_f` (abs) | 0.05 | 0.03 | 9.6e-3 |
| `test_alignment_elastic_distance` | distance 0–1 (rel) | 0.15 | 1e-10 (default DP) | 3.4e-15 |
| `test_alignment_pair_align` | γ, f∘γ with default DP (abs) | — | 1e-10 (new) | 1.1e-16 / 1.0e-15 |
| `test_alignment_pair_align` | γ, f∘γ with legacy DP (abs) | 0.05 / 0.1 | unchanged | 0.02 / 0.039 |
| `test_alignment_karcher_mean` | rank ρ / rel. L2 | 0.99 / 0.05 | 0.995 / 0.05 | 0.9993 / 0.0160 |
| `test_alignment_distance_matrix` | 5×5 distances (rel) | 0.15 | 1e-10 (default DP) | 3.4e-15 |
| `test_elastic_cross_distance_vs_r` | 3×3 distances (rel) | 0.2 | 1e-10 (default DP) | 1.4e-15 |
| `test_elastic_decomposition_vs_r` | amplitude (rel) | 0.2 | 1e-10 (default DP) | 3.4e-15 |
| `test_elastic_decomposition_vs_r` | Fisher-Rao phase (abs) | — | 0.05 (new) | 0.017 |
| `test_elastic_tolerance_center_vs_r` | rank ρ | 0.97 | 0.98 | 0.9967 |
| `validate_elastic_vert_fpca` | eigenvalues (rel) / cum. var. | 1e-6 / 1e-6 | 1e-12 / 1e-12 | 8.8e-16 / 2.2e-16 |
| `validate_elastic_vert_fpca` | \|scores\| (abs) | — | 1e-10 (new) | 8.0e-15 |
| `validate_elastic_horiz_fpca` | eigenvalues (rel) / cum. var. | 1e-6 / 1e-6 | 5e-9 / 1e-9 | 1.3e-9 / 2.1e-10 |
| `validate_elastic_horiz_fpca` | \|scores\| (abs) | — | 1e-8 (new) | 2.0e-9 |
| `validate_elastic_joint_fpca` | eigenvalues (rel) / cum. var. | 1e-6 / 1e-6 | 5e-9 / 1e-9 | 1.0e-9 / 1.9e-10 |
| `validate_elastic_joint_fpca` | \|scores\| (abs) | — | 1e-6 (new) | 2.7e-7 |
| `validate_elastic_pcr_vert` | SSE (rel) / fitted / R² | 0.05 / 0.1 / 0.05 | 0.03 / 0.08 / 0.03 | 0.0038 / 0.026 / 0.0037 |
| `validate_elastic_pcr_horiz` | SSE (rel) / fitted / R² | 0.05 / 0.1 / 0.05 | 0.05 / 0.08 / 0.05 | 0.0074 / 0.015 / 0.0070 |
| `validate_elastic_pcr_combined` | SSE (rel) / fitted / R² | 0.05 / 0.1 / 0.05 | 0.01 / 0.08 / 0.01 | 0.0022 / 0.0070 / 0.0021 |
| `validate_elastic_amp_changepoint` | CUSUM / statistic (rel) | 0.05 | unchanged | 0.0200 (constant) |

### Where agreement stays loose, and why

- **Legacy (classic) DP vs fdasrvf 2.6.0.** The two DP models pick warps up to four
  grid cells apart (max |Δγ| = 0.08 over 30 pairs, one cell = 0.02 for the pair 0–1).
  fdars' elastic distance is computed by re-differentiating f₂∘γ, which reacts
  strongly to warp kinks. A one-cell change moves that distance by up to 36 %
  (5×5 matrix) or 31 % (3×3 cross matrix). This is a difference between DP models,
  not a bug; the default DP (GH #102) agrees to 1e-15, and the legacy engine is
  compared on γ / f∘γ at the old tolerances.
- **Karcher mean / elastic tolerance centre / elastic PCR.** fdars runs its own
  Karcher iteration on central-difference SRSFs. `time_warping` uses DPQ2 on spline
  SRSFs and has its own centring and stopping rules. The estimates differ at the 1–2 %
  level even with the same DP (default DP: relative L2 0.016, PCR SSE ≤ 0.74 %;
  legacy DP: 0.015, ≤ 1.6 %), because the SRSF estimator and the iteration differ.
- **Horizontal / joint FPCA (~1e-9).** fdasrvf's `SqrtMean` stops at
  ‖v̄‖ < 1e-8, so fdars' Karcher mean on the ψ-sphere differs by its residual.
- **Fisher-Rao phase distance (0.017).** For the same warp, fdars computes ψ = √γ'
  with a 5-point stencil and fdasrvf's `gam_to_psi` uses central differences. On a
  piecewise-linear DP warp this gives 0.1245 vs 0.1074. Recomputing with central
  differences reproduces fdasrvf exactly.
- **SRSF round-trip (9.6e-3).** fdasrvf 2.6.0's `srvf_to_f` integrates q·|q| with a
  spline cumulative integral, and fdars uses a trapezoidal cumulative sum.
- **Elastic changepoint (2.000 %).** The reference is a manual CUSUM on
  `time_warping`-aligned curves, which is unchanged in 2.6.0 because the data has no
  phase variation. The constant 2 % offset comes from quadrature normalisation:
  uniform 1/m sums in R vs Simpson weights in fdars, i.e. m/(m−1) for this
  sinusoid. It is not an alignment effect, so the tolerance is left as it was.
- **`balance_c` of joint FPCA.** fdasrvf 2.6.0 chooses C = 7.354 (the old version
  chose 2.713), and fdars' own optimiser chooses 3.543. The test passes fdasrvf's C
  so that the FPCA itself is compared.

## Reproducibility

### Regenerate R references
```bash
cd validation && Rscript R/run_all.R
```
`R/helpers.R` puts `~/.cache/R-lib` (pinned fdasrvf 2.6.0) at the front of `.libPaths()`,
because `R_LIBS_USER` would otherwise load an older fdasrvf. Scripts that start parallel
R workers also need `R_LIBS=~/.cache/R-lib` in the environment. None of the current
fdasrvf scripts use parallel workers.

### Regenerate Python references
```bash
cd validation && python generate_new_features.py
```

### Run all validation tests
```bash
cargo test -p fdars-core --features linalg
```

### Run specific test suites
```bash
cargo test --test validate_against_r --features linalg    # R/Python validation
cargo test --test validate_new_modules --features linalg   # newer modules
```

### Install R dependencies
```bash
Rscript validation/R/install_deps.R
```

### Install Python dependencies
```bash
cd validation && pip install tslearn fdasrsf scipy numpy
```
