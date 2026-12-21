---
quick_id: 261221-wo6
issue: 114
status: complete
commits:
  - 7c4eec8f feat(quick-261221-wo6): Dai-Genton ms_outlyingness, aligned_mean, phase_fraction, basis domain, no panics in elastic_align_pair*
---
# Summary — GH #114 (naming/doc clarifications + MS-plot + align-pair panics)

## Public API added
- `outliers::{ms_outlyingness, MsOutlyingnessConfig, MsOutlyingnessResult}` (+ crate root)
  — new file `fdars-core/src/outliers/ms_plot.rs`.
- `KarcherMeanResult::aligned_mean()`, `ShapeMeanResult::aligned_mean()`.
- `AlignmentQuality::phase_fraction()`; field `phase_amplitude_ratio` `#[deprecated]`.
- `basis::{fdata_to_basis_with_range, basis_to_fdata_with_range}` (+ crate root),
  new field `BasisProjectionResult::domain` (struct is `#[non_exhaustive]`).
- `alignment::try_elastic_align_pair` (+ crate root).

## Per item
1. **MS-plot.** O = (X − med)/MAD with MAD = 1.4826·median|X − med| (R `mad`), MO = mean,
   VO = mean of squares (1/m, paper; fdaoutlier uses var → ·m/(m−1)). Zero-MAD time
   points skipped. Distance: squared Mahalanobis w.r.t. **raw** MCD (h = ⌊(n+3)/2⌋,
   sample cov divisor h−1, no consistency scaling); cutoff Hardin–Rocke
   `c(ν−1)/(2ν)·d ~ F(2, ν−1)`, q = 0.993, c exact (closed-form χ² CDFs, not Monte
   Carlo as in fdaoutlier), ν via Croux–Haesbroeck asymptotics × HR small-sample
   correction. **No MCD existed in the crate** → implemented FAST-MCD without
   partitioning: all C(n,3) elemental starts if ≤ 5000 (n ≤ 32), else `n_starts`
   (500) seeded random starts; 2 C-steps each, 10 best refined to convergence.
   Validation (script `ms_reference.R`, R + fdaoutlier 0.2.1 installed into
   ~/.cache/R-lib, robustbase): MO/VO match `dir_out` to 1e-9; MCD subset identical to
   `robustbase::covMcd(...)$best`; center/cov/distances/c/ν/cutoff/flags match R
   computations. Issue ranking: shift |MO| rank 1, flipped VO rank 1, oscillation VO
   rank 2. `fdaoutlier::msplot` flags {1,2,3,10,26} on the reference set (reweighted
   MCD + simulated tables); the paper rule flags 11 rows — documented (VO is skewed).
   Rustdoc note added to `magnitude_shape_outlyingness`.
2. Level drift documented on `KarcherMeanResult::mean`, `ShapeMeanResult::mean`,
   `karcher_mean`; `aligned_mean()` added (method, so no struct/constructor change).
   Test reproduces drift (noisy bumps: mean end ≥ 1 below aligned mean; aligned mean end
   equals data mean end).
3. `AlignmentQuality` is **not** `#[non_exhaustive]` → adding a field would break struct
   literals; added a method instead and deprecated the field (no `since`, version TBD).
4. `range: Option<(f64,f64)>`; `None` ⇒ bit-identical to old fns (tested, B-spline +
   Fourier, non-uniform grid). Issue reproducer: grid-span reconstructs x(2s); explicit
   domain reconstructs x(s) (< 1e-2 B-spline, < 1e-10 Fourier).
5. Panics reproduced (all mismatch permutations, plus constrained+landmarks with m < 2).
   Infallible fns now return NaN-flagged results (identity gamma, NaN f_aligned/distance).
   **Deviation:** the one mismatch that did not panic (f2 longer than argvals, silently
   aligning a prefix) is now also NaN-flagged (documented in CHANGELOG). m ∈ {0,1} with
   equal lengths and no landmarks unchanged. `try_elastic_align_pair` added.

## Gates
- `cargo fmt --all` clean.
- `cargo test --lib` filters outliers, basis::, alignment::{pairwise,constrained,quality,
  amp_phase,issue114,shape,tests}: 475 passed; ms_plot 7/7; basis with_range 3/3.
- Doc tests (ms_outlyingness, aligned_mean, try_elastic_align_pair, *_with_range,
  karcher/alignment/basis filters): 25 passed.
- `cargo clippy -p fdars-core --all-targets --features linalg,parallel -D warnings`: clean.
- `cargo check -p fdars-core --features serde`: clean.
- Not run: full suite, no-default-features (no parallel code touched).
