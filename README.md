<!-- generated-by: gsd-doc-writer -->
<p>
  <picture>
    <source media="(max-width: 600px)" srcset="assets/readme/header-mobile.svg">
    <img src="assets/readme/header.svg" alt="fdars · Functional Data Analysis, in Rust" width="1200">
  </picture>
</p>

# Functional Data Analysis (FDA)

[![Rust CI](https://github.com/sipemu/fdars/actions/workflows/rust-ci.yml/badge.svg)](https://github.com/sipemu/fdars/actions/workflows/rust-ci.yml)
[![Crates.io](https://img.shields.io/crates/v/fdars-core.svg)](https://crates.io/crates/fdars-core)
[![Documentation](https://docs.rs/fdars-core/badge.svg)](https://docs.rs/fdars-core)
[![codecov](https://codecov.io/gh/sipemu/fdars/graph/badge.svg)](https://codecov.io/gh/sipemu/fdars)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

High-performance Functional Data Analysis tools implemented in Rust, with Python bindings.

## Packages

| Package | Language | Registry | Folder | Status |
|---------|----------|----------|--------|--------|
| fdars-core | Rust | crates.io | `fdars-core/` | [![Crates.io](https://img.shields.io/crates/v/fdars-core.svg)](https://crates.io/crates/fdars-core) |
| pyfda | Python | GitHub | [sipemu/pyfda](https://github.com/sipemu/pyfda) | Python bindings |

## Features

| Area | Capabilities |
|------|-------------|
| **Core** | Simulation (KL expansion, GP with 8 kernels), functional operations, smoothing (NW, local polynomial, k-NN), spline interpolation, basis representations (B-spline, Fourier, P-spline) |
| **Descriptive** | 8 depth measures + streaming online depth, functional summary statistics (variance, std, covariance, depth-based median, trimmed mean), 12 distance metrics (Lp, DTW, elastic, semimetrics, KL), LRT outlier detection |
| **Regression** | Scalar-on-function (FPC, kernel, logistic, robust), function-on-scalar (FOSR, 2D FOSR, FANOVA), FPCA, PLS, ridge, mixed effects; wavelet-domain regressors (`wcr`: PCR/PLS in wavelet space, `wnet`: elastic-net) |
| **Classification** | LDA, QDA, k-NN, kernel, DD-classifier, naive Bayes, SVM, conformal prediction sets; k-means, fuzzy c-means, GMM |
| **Elastic Alignment** | SRSF/DP alignment, Karcher mean (1-D/N-D), TSRVF, Bayesian (pCN MCMC), closed curves, transfer alignment, partial matching, multi-resolution, generative models, geodesics, FPNS, lambda CV, peak persistence |
| **Elastic Robust** | Karcher median, trimmed mean, SRVF outlier detection, elastic depth, shape CIs, diagnostics, warp statistics, phase box plots, shape analysis |
| **Elastic Models** | Elastic FPCA (vertical/horizontal/joint), jfPCA fit/transform seam (`jfpca_fit`/`JfpcaModel`/`.transform()`), elastic regression, PCR, logistic, scalar-on-shape (ScoSh), changepoint detection, elastic clustering |
| **SPM** | T²/SPE Phase I/II, EWMA, MEWMA, CUSUM, adaptive EWMA, FRCC, profile monitoring; bootstrap/KDE limits, ARL, partial-domain, elastic SPM, iterative Phase I, Western Electric/Nelson rules |
| **Explainability** | PDP/ICE, SHAP, ALE, LIME, Sobol, Friedman H, anchors, counterfactuals, prototype/criticism; influence diagnostics, VIF, calibration (ECE, Brier), saliency maps; `FpcPredictor` trait; VEESA: model-agnostic permutation feature importance (`elastic_pfi`), principal-direction reconstruction (`JfpcaModel::principal_directions`), end-to-end `veesa_pipeline` |
| **Inference** | Tolerance bands (FPCA, conformal, Degras, exponential, elastic), conformal prediction (split, Jackknife+, CV+), equivalence testing (TOST); inductive elastic conformal anomaly detection (`elastic_conformal_anomaly`, `elastic_conformal_anomaly_full` for few calibration curves, amplitude/phase/combined `NonConformityScore`) |
| **Time Series** | Seasonal detection (FFT, ACF, Autoperiod, SAZED, Lomb-Scargle, SSA, matrix profile), detrending (polynomial, LOESS, STL); wavelet DWT (Haar + Daubechies db2–db10, multi-level Mallat pyramid via `decompose`/`reconstruct`) |
| **Specialized** | Streaming depth (online O(log N)), irregular data (CSR, kernel estimation) |
| **Autodiff** | Forward-mode differentiable core (`Scalar` trait + `Dual<T>` number); `soft_dtw_distance_generic` and FPCA score projection are differentiable via `Dual<f64>`; multi-input `grad`/`jacobian` API; gradient verified against closed-form and central finite differences |

## Installation

### Rust (fdars-core)

```toml
[dependencies]
fdars-core = "0.52"
```

Or install from the repository:

```toml
[dependencies]
fdars-core = { git = "https://github.com/sipemu/fdars" }
```

### Python (pyfda)

Python bindings are available via [sipemu/pyfda](https://github.com/sipemu/pyfda):

```bash
pip install git+https://github.com/sipemu/pyfda
```

## Feature Flags

- `parallel` (default): Enable rayon-based parallel processing
- `linalg`: Enable linear algebra features (faer, ridge regression) — requires Rust 1.87+
- `serde`: Add `Serialize`/`Deserialize` to core types and enable JSON support
- `js`: Enable WASM support with JS random number generation

For WASM builds, disable default features:

```toml
[dependencies]
fdars-core = { version = "0.52", default-features = false }
```

## Data Layout

Functional data is represented using the [`FdMatrix`](https://docs.rs/fdars-core/latest/fdars_core/matrix/struct.FdMatrix.html) type, a column-major matrix wrapping a flat `Vec<f64>` with safe `(i, j)` indexing and dimension tracking:
- For n observations with m evaluation points: `data[(i, j)]` gives observation i at point j
- Zero-copy column access via `data.column(j)`, row gather via `data.row(i)`
- nalgebra interop via `to_dmatrix()` / `from_dmatrix()` for SVD operations
- 2D surfaces (n observations, m1 x m2 grid): stored as n x (m1*m2) matrices

## Quick Start

```rust
use fdars_core::{FdMatrix, fdata, depth};

// Create sample functional data (3 observations, 10 points each)
let n = 3;
let m = 10;
let data: Vec<f64> = (0..(n * m)).map(|i| (i as f64).sin()).collect();
let mat = FdMatrix::from_column_major(data, n, m).unwrap();
let argvals: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();

// Compute mean function
let mean = fdata::mean_1d(&mat);

// Compute Fraiman-Muniz depth
let depths = depth::fraiman_muniz_1d(&mat, &mat, true);
```

## Examples

28 runnable examples in [`fdars-core/examples/`](fdars-core/examples/):

| # | Example | Topics |
|---|---------|--------|
| 01 | [Simulation](fdars-core/examples/01_simulation/) | KL expansion, GP generation |
| 02 | [Functional Operations](fdars-core/examples/02_functional_operations/) | Mean, derivatives, norms |
| 03 | [Smoothing](fdars-core/examples/03_smoothing/) | NW, local polynomial, k-NN |
| 04 | [Basis Representation](fdars-core/examples/04_basis_representation/) | B-splines, Fourier, P-splines |
| 05 | [Depth Measures](fdars-core/examples/05_depth_measures/) | 8 depth measures, outlier ranking |
| 06 | [Distances](fdars-core/examples/06_distances_and_metrics/) | Lp, DTW, elastic, semimetrics |
| 07 | [Clustering](fdars-core/examples/07_clustering/) | K-means, fuzzy c-means |
| 08 | [Regression](fdars-core/examples/08_regression/) | FPCA, PLS |
| 09 | [Outlier Detection](fdars-core/examples/09_outlier_detection/) | LRT bootstrap |
| 10 | [Seasonal Analysis](fdars-core/examples/10_seasonal_analysis/) | FFT, Autoperiod, SAZED |
| 11 | [Detrending](fdars-core/examples/11_detrending/) | Polynomial, LOESS, STL |
| 12 | [Streaming Depth](fdars-core/examples/12_streaming_depth/) | Online depth |
| 13 | [Irregular Data](fdars-core/examples/13_irregular_data/) | CSR storage, kernel estimation |
| 14 | [Complete Pipeline](fdars-core/examples/14_complete_pipeline/) | End-to-end workflow |
| 15 | [Tolerance Bands](fdars-core/examples/15_tolerance_bands/) | FPCA, conformal, Degras SCB |
| 16 | [Elastic Alignment](fdars-core/examples/16_elastic_alignment/) | SRSF, DP, Karcher mean |
| 17 | [Equivalence Test](fdars-core/examples/17_equivalence_test/) | Functional TOST |
| 18 | [Landmark Registration](fdars-core/examples/18_landmark_registration/) | Constrained alignment |
| 19 | [TSRVF](fdars-core/examples/19_tsrvf/) | Transported SRVF |
| 20 | [Scalar-on-Function](fdars-core/examples/20_scalar_on_function/)` *` | FPC linear, logistic, kernel |
| 21 | [Function-on-Scalar](fdars-core/examples/21_function_on_scalar/)` *` | FOSR, FANOVA |
| 22 | [GMM Clustering](fdars-core/examples/22_gmm_clustering/)` *` | GMM-EM, BIC/ICL |
| 23 | [Classification](fdars-core/examples/23_classification/)` *` | LDA, QDA, k-NN, DD |
| 24 | [Mixed Effects](fdars-core/examples/24_mixed_effects/)` *` | FAMM, REML |
| 25 | [Explainability](fdars-core/examples/25_explainability/)` *` | SHAP, ALE, PDP, anchors |
| 26 | [Elastic Analysis](fdars-core/examples/26_elastic_analysis/)` *` | Elastic FPCA, regression, PCR |
| 27 | [SPM](fdars-core/examples/27_spm/) | Phase I/II, EWMA, CUSUM, rules |
| 28 | [Berkeley Growth](fdars-core/examples/28_berkeley_growth/) | Growth-curve case study: P-spline smoothing, GCV/AIC/BIC selection, 10-fold CV, PLS |

`*` requires `--features linalg`

Run with `cargo run -p fdars-core --example <name>` (add `--features linalg` where marked).

## Performance

A single-threaded head-to-head of `fdars-core` against scikit-fda 0.10.1 and the R FDA ecosystem, on identical seeded inputs, at the largest grid cell (N=500, M=200):

<!-- BEGIN GENERATED: headline -->
_Generated by `benchmarks/render_report.py` from comparison.csv — do not edit by hand._

| Op | N | M | fdars (ms) | scikit-fda (ms) | R (ms) | fdars vs scikit-fda | fdars vs R |
|----|---|---|------------|------------------|--------|----------------------|------------|
| fpca | 500 | 200 | 10.152 | 12.357 | 41.017 | 1.22× faster | 4.04× faster |
| basis_smoothing | 500 | 200 | 0.834 | 4.199 | 4.324 | 5.04× faster | 5.19× faster |
| depth | 500 | 200 | 3.511 | 15.591 | 8.855 | 4.44× faster | 2.52× faster |
| functional_boxplot | 500 | 200 | 3.617 | 16.616 | 21.627 | 4.59× faster | 5.98× faster |
| fpcr | 500 | 200 | 10.241 | 12.636 | 1049.904 | 1.23× faster | 102.52× faster |
| elastic | 500 | 200 | 16.981 | 38.201 | 37.229 | 2.25× faster | 2.19× faster |

† fdars measurement failed the noise gate (RSD >= 5% or CI-width >= 5%) — not headlined as significant.
<!-- END GENERATED: headline -->

fdars leads scikit-fda and R on every op that passed the noise gate at this cell — none were comparable or slower. The one committed optimization win in the v0.47.0 pass, `face_covariance`, is headlined at a pinned, noise-clean **1.19× faster** (not the larger but unpinned/noisy 3.45× figure from an earlier phase); the SVD path was already near-optimal and is reported as such.

**Elastic row: re-measured after v0.49.0 (GH #104).** The other rows date from the v0.47.0 run; the `elastic` row was re-measured on 2026-12-17 on current `main`. v0.49.0 made fdasrvf 2.6.0's DP the default (63 coprime moves, piecewise-linear edge cost; GH #102). In v0.49.0 as released that DP costs about five times the old one per pair, so the previous elastic speed claim (measured with the old DP) did not hold for 0.49.0. The bit-identical speedup of GH #103 (unreleased, on `main`) more than recovers the cost. The comparators pinned by the harness (scikit-fda 0.10.1 with fdasrsf 2.7.2, and fdasrvf 2.5.0) still run the older, cheaper DP (35 moves, piecewise-constant), so this row compares different DPs and different warps. In repeated quiet-window measurements fdars is about twice as fast as both. It is still about twice as fast when it runs the same legacy DP as they do (`WarpOptimConfig::legacy()`). Against fdasrvf 2.6.0, which runs the same DP as the fdars default, it is about five times as fast. The [performance report](documentation/PERFORMANCE.md#elastic-alignment-re-measured-for-v0490-gh-104) has these numbers and the noise-gate status of every cell.

See the [full performance report](documentation/PERFORMANCE.md) for the complete N×M grid, before/after tables, scaling analysis, full methodology, and step-by-step reproduction instructions.

With the `parallel` feature (enabled by default), computationally intensive operations use `rayon` for multi-core performance. The library also supports WASM targets with sequential execution.

## Documentation

- **Rust Crate**: [https://docs.rs/fdars-core](https://docs.rs/fdars-core)
- **Python Package**: [https://github.com/sipemu/pyfda](https://github.com/sipemu/pyfda)

### Guides (`documentation/`)

- [Getting Started](documentation/GETTING-STARTED.md) — install, first program, running the examples
- [Architecture](documentation/ARCHITECTURE.md) — `FdMatrix` layout, module map, error model, parallelism
- [Configuration](documentation/CONFIGURATION.md) — Cargo feature flags, MSRV, build targets
- [Development](documentation/DEVELOPMENT.md) — conventions, adding modules, local gates, CI
- [Testing](documentation/TESTING.md) — test layout, run commands, benchmarks, coverage
- [Performance](documentation/PERFORMANCE.md) — head-to-head vs scikit-fda and R, before/after optimization, N×M scaling, reproduction steps

## License

MIT
