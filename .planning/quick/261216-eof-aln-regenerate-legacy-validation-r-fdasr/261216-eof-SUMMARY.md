---
quick_id: 261216-eof
issue: 93
status: complete
commits:
  - 107addca test(quick-261216-eof): regenerate legacy fdasrvf goldens with 2.6.0, tighten tolerances
---
# Summary: legacy fdasrvf goldens regenerated with fdasrvf 2.6.0 (GH #93)

Tests, validation data and docs only. No library code or numeric change, and no public API.

## Regenerated (fdasrvf 2.6.0, R 4.6.1; `_meta` block in every file)
`alignment_expected.json`, `elastic_fpca.json`, `elastic_regression.json`,
`elastic_changepoint.json`, `tolerance_expected.json`. In the last file only the fdasrvf
`elastic_tolerance` block changed; the fda.usc and KernSmooth fields are bit-identical.
`helpers.R` prepends `~/.cache/R-lib` and adds `pkg_versions()`. No script uses parallel
workers (`elastic.pcr.regression` and `time_warping` both default to `parallel = FALSE`).

Provenance of the old values: fdasrvf 2.5.0 (`~/R/library`) reproduces their SRSF and
pair-alignment values bit-for-bit but not `time_warping`, so they came from fdasrvf
older than 2.5.0.

## Key findings
- fdasrvf 2.5.1+ `f_to_srvf` uses a spline derivative, which is up to 0.58 away from
  fdars' central differences on `alignment_30x51`. The goldens now use
  `fdasrvf:::gradient` (fdars' convention). The API values are kept in `fdasrvf_api` and
  are not asserted.
- fdars `WarpOptimConfig { nbhd_dim: 10, dp_cost: PiecewiseLinear }` reproduces fdasrvf
  2.6.0's default DP exactly (max |Δγ| 2.2e-16 over 30 ordered pairs). The classic
  default DP differs by up to 4 grid cells, which moves the re-differentiated distances
  by up to 36 %.
- The old 8.5 % distance gap came from the R helper using trapezoidal weights where fdars
  uses Simpson's. The helper now uses Simpson weights.
- The Fisher-Rao phase gap of 0.017 comes from the γ' stencil (fdars 5-point, fdasrvf
  central); recomputing with central differences reproduces fdasrvf exactly.
- The horizontal and joint FPCA gap (~1e-9) comes from the stopping rule of fdasrvf's
  `SqrtMean` (‖v̄‖ < 1e-8).

## Tolerances (before → after, observed)
- SRSF: 0.05 → 1e-12 (5.6e-15). Round-trip vs R: 0.05 → 0.03 (9.6e-3).
- Elastic distance, 5×5 matrix, 3×3 cross, decomposition amplitude: 0.15 / 0.15 / 0.2 / 0.2
  rel → 1e-10 with the 2.6.0-equivalent DP (≤ 3.4e-15).
- Pair γ / f∘γ: new 1e-10 checks with the 2.6.0 DP (1e-16 / 1e-15). The default-DP checks
  stay at 0.05 / 0.1 (observed 0.02 / 0.039).
- New Fisher-Rao phase check: 0.05 abs (0.017).
- Karcher ρ 0.99 → 0.995 (0.9992); relative L2 stays 0.05 (0.0151). Elastic tolerance
  centre ρ 0.97 → 0.98 (0.994).
- Vertical FPCA eigenvalues and cumulative variance: 1e-6 → 1e-12 (8.8e-16). Horizontal and
  joint: eigenvalues 1e-6 → 5e-9 (≤ 1.3e-9), cumulative variance 1e-6 → 1e-9. New |score|
  checks at 1e-10, 1e-8 and 1e-6 (observed 8e-15, 2e-9 and 2.7e-7).
- PCR SSE / fitted / R² go from 0.05 / 0.1 / 0.05 to: vertical 0.03 / 0.08 / 0.03,
  horizontal 0.05 / 0.08 / 0.05 (observed SSE 1.6 %, so unchanged), combined
  0.01 / 0.08 / 0.01.
- Changepoint: unchanged (5 %). The data is bit-identical, and the constant 2.000 % offset
  comes from quadrature normalisation, not alignment.

## Gates
- `cargo fmt --all --check`: clean.
- `cargo test -p fdars-core --features linalg --test validate_against_r` with the alignment,
  elastic, tolerance, conformal and degras filters: 24/24 pass. Sequential mode
  (`--no-default-features --features linalg`), alignment and elastic filters: 18/18 pass.
- `cargo clippy -p fdars-core --all-targets --features linalg,parallel -- -D warnings`: clean.

## Not done / notes
- The default fdars DP was left as it is (the runbook requires non-breaking changes). Its
  gap to fdasrvf 2.6.0 is documented. Whether to change the default is a separate
  decision.
- A temporary probe test (`tests/zz_probe93.rs`) was used to measure errors and was deleted.
