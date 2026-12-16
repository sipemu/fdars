---
quick_id: 261216-eof
issue: 93
---
# Plan: regenerate legacy fdasrvf validation goldens with fdasrvf 2.6.0 (GH #93)

## Goal
The fdasrvf-backed expected JSON in `validation/expected/` (alignment, elastic FPCA,
elastic regression, elastic changepoint, tolerance's elastic block) were produced by an
unrecorded fdasrvf version and are checked with loose 5–20 % tolerances. Regenerate with
fdasrvf 2.6.0, record versions, measure fdars' agreement, tighten tolerances with a
3–5x margin over the observed error; explain residual gaps in VALIDATION.md.

## Tasks
1. Add a `.libPaths(c("~/.cache/R-lib", ...))` prefix + `pkg_versions()` helper in
   `validation/R/helpers.R`; record `_meta` (R + package versions) in each regenerated JSON.
2. Regenerate: validate_alignment.R, validate_elastic_fpca.R, validate_elastic_regression.R,
   validate_elastic_changepoint.R, validate_tolerance.R (non-fdasrvf parts must stay
   bit-identical; check diff).
3. Instrument consuming tests in `fdars-core/tests/validate_against_r.rs` (print observed
   errors), run them, then tighten each tolerance; document in VALIDATION.md.
4. No library code changes. No tolerance loosening.

## Gates
cargo fmt; targeted `cargo test --test validate_against_r --features linalg <filters>`;
clippy --all-targets --features linalg,parallel -D warnings.
