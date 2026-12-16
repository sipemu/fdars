---
quick_id: 261216-2hw
slug: verify-alignment-quality-vs-scikit-fda-a
issue: 87
status: complete
---
# Quick 261216-2hw: parity of `alignment_quality` and `elastic_tolerance_band` (GH #87) — SUMMARY

## Verdicts
1. **`alignment_quality` vs scikit-fda 0.10.1 `AmplitudePhaseDecomposition`: documented
   deviation, plus an opt-in compatible function.** fdars's split is a plain
   difference of variances. `total_variance` equals skfda's `MSE_total` exactly, but
   `amplitude_variance = MSE_amp / C_R` (no `C_R` factor), so `phase_amplitude_ratio`
   equals skfda's `R²` only when `C_R = 1`. On the golden data `C_R = 0.857`, which gives
   fdars ratio 0.481 against skfda R² 0.555. This is a different estimand, not a bug, so
   the numerics are unchanged. New `amplitude_phase_decomposition` reproduces skfda to
   1e-12.
2. **`elastic_tolerance_band` vs fdasrvf 2.6.0 `pcaTB`: documented deviation (not
   comparable as an output).** pcaTB runs `time_warping` → `jointFPCA(m)` →
   `tolerance::mvtol.region` (KM Monte Carlo) and returns a scalar hyper-ellipsoid factor
   on the joint PC scores (here 67.494). fdars returns a bootstrap band over t on the
   aligned curves (amplitude-only plain FPCA). Only the alignment stage is comparable:
   - Exact: with fdasrvf's aligned curves fed in, the band centre equals `rowMeans(fn)`
     (< 1e-9, limited by the 10-decimal literals).
   - Measured: on the full fdars pipeline, the band centre vs R's aligned mean differs
     by 2.04 % relative L2 (the unaligned mean differs by 33.8 %). The cause is the DP
     discretisation. The classic engine uses a 7-neighbourhood piecewise-constant edge
     cost; fdasrvf 2.6.0 uses a 10-neighbourhood exact piecewise-linear cost. The
     fdasrvf/fdasrsf pairwise warp of curves 1→2 equals fdasrsf DP2 exactly. fdars with
     `nbhd_dim=10` + `PiecewiseLinear` was still one grid step (0.0125) off on that pair.
     That run went through fdars's own `srsf_transform`, whose SRSF inputs differ from
     fdasrsf's `f_to_srsf`, so this is unverified and not a DP-engine finding. The
     existing DP2 golden (`dp_options_tests.rs`) feeds identical SRSFs and matches to
     1e-12.
   - Not comparable: the tolerance factor/region vs the band, and jointFPCA (R uses
     mid-point augmentation `id = round(M/2)` and C ∈ [0, max(qn)+1]) vs fdars's FPCA.
   No pcaTB compatibility mode was added because it is not cheap: it needs R-convention
   jointFPCA plus a KM/closed-form `mvtol.region` with non-central χ² quantiles. A
   "pcaTB-style tolerance region" stays a backlog gap.

## Gap-report caveat update (reports/ is untracked; note only)
Replace "exact equivalence of `alignment_quality` to scikit-fda's R²/C_R … and of
`elastic_tolerance_band` to `pcaTB` was not verified" with: "`alignment_quality`'s ratio is the
C_R = 1 special case of scikit-fda's R² (verified); the exact Kneip–Ramsay decomposition is
`amplitude_phase_decomposition` (matched to 1e-12). `elastic_tolerance_band` is not equivalent to
`pcaTB` (band vs joint-FPCA tolerance ellipsoid); only alignment is shared (≈2 % on aligned
mean). A pcaTB-style region remains a gap." Table row `AmplitudePhaseDecomposition` → matched.

## Commits
- `c25d1dfe` feat(quick-261216-2hw): Kneip-Ramsay amplitude_phase_decomposition (scikit-fda parity) (refs #87)
- `ce6b2f33` test(quick-261216-2hw): pcaTB parity tests, elastic_tolerance_band deviation docs, CHANGELOG (closes #87)

## Public API added (additive)
- `alignment::amplitude_phase_decomposition(data, registered, argvals) -> Result<AmplitudePhaseDecomposition, FdarError>`
- `AmplitudePhaseDecomposition { r_squared, mse_amplitude, mse_phase, mse_total, c_r }`
  (`#[non_exhaustive]`, serde-gated); both re-exported at crate root.
- No existing signature or numeric changed (docs only on `alignment_quality`,
  `AlignmentQuality`, `elastic_tolerance_band`).

## Tests
- `alignment/amp_phase_decomposition_tests.rs`: scikit-fda golden (5 quantities, 1e-12),
  `alignment_quality` relation pin, identity registration, additivity + scale invariance,
  error branches; plus a doctest.
- `tolerance/elastic_golden.rs`: band centre on fdasrvf alignment (exact) and the alignment
  stage vs `time_warping` (measured bound 0.025, measured 0.0204).

## Reference setup / gotchas
- scikit-fda 0.10.1 in `~/.cache/fdars-golden-venv` (Python 3.14) failed to import metrics
  with multimethod 2.1 ("metaclass conflict"). Downgraded to `multimethod<2` (1.12).
- fdasrvf `pcaTB` uses `time_warping(parallel = TRUE)`. Its PSOCK workers ignore an
  in-session `.libPaths()` and `~/.Renviron` sets `R_LIBS_USER=~/R/library` (fdasrvf
  2.5.0), so the workers silently ran 2.5.0's DP (20 non-converged iterations, different
  mean). Use `R_LIBS=~/.cache/R-lib Rscript …`.

## Gates
- `cargo fmt --all` ✓; targeted lib tests (amp_phase_decomposition, tolerance::, alignment::quality:
  83 passed) ✓; doc tests (3) ✓; `cargo clippy -p fdars-core --all-targets --features
  linalg,parallel -- -D warnings` ✓ (after a clippy nonminimal-bool fix to the energy guard, an equivalent rewrite; the targeted tests ran before that fix); `cargo check -p fdars-core --features serde` ✓.

## Not done
- No pcaTB/bootTB compatibility mode (see verdict 2).
- Optional follow-up: a `time_warping`-parity Karcher mode (nbhd 10 + PiecewiseLinear +
  fdasrsf-style SRSF) to tighten the ≈2 % alignment-stage agreement.
