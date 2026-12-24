---
quick_id: 261224-5td
issue: 140
status: complete
---
# Summary: GH #140, landmarks on grid points, silent non-registration, decreasing warps

Results that were right keep their bits, except `elastic_pcr` in one of 28 cases, where a decreasing
warp inside the search for `balance_c` had affected the choice (see "Before and after").

## Findings

| Finding | Holds? | Done |
|---|---|---|
| 1. `detect_landmarks` misses crossings on grid points | yes | fixed |
| 2. `detect_and_register` registers nothing if one curve has no landmark | yes, but it could be seen: `target_landmarks` is empty, and so is the entry of the curve in `landmarks`. Neither was documented, and the `try_*` version returned `Ok` | error from `try_detect_and_register`, documented for the plain function |
| 3. `landmark_register` with landmarks for another number of curves | yes, and the docs already said it | docs now say plainly that nothing is registered |
| 4a. `psi_to_gam` can decrease | yes, but **not for the example in the issue**: [0, 1, 0.67, 0.67, 0.67] never decreased on the even grid or on 300,000 random grids. [3, 0, 0, 1, 1] on an even grid does (0.96, then 0.64) | fixed |
| 4b. `normalize_warp` can end above the domain | yes for direct calls; no warp from a caller in the probe did | fixed |

## Decisions

- **Run of zeros:** one crossing in the middle, in time, between the first and the last zero. This does
  not depend on the direction of time. Zeros without a sign change or at the ends are no crossing.
- **Inflections** follow the same rules, applied to the second derivative.
- Signs are compared directly instead of through a product, which underflowed for values around 1e-200.
- **Registration without landmarks:** error with `parameter = "data"` that names the first curve without
  a landmark. Kind `Custom` is an error for `kind`. `expected_count = 0` asks for nothing and stays `Ok`.
  Fewer landmarks than `expected_count`, but at least one, also stays `Ok`, as documented before; the length of
  `target_landmarks` tells.
- **`psi_to_gam`:** starts at 0 and takes the running maximum after normalisation. The trapezoidal rule on
  the pairs concerned would give a warp that increases there instead of a flat piece. But most
  callers apply `normalize_warp`, which already took the running maximum, so their valid
  results would have changed.
- **`normalize_warp`:** interior values above the end of the domain are set to the end.

**For a decision:** the return value of the plain `detect_and_register` was left alone, as asked. By the
rule of #118 (NaN where the `try_*` version gives an error) it would return NaN curves. I would leave it until
1.0, where the `try_*` version is to replace it: unchanged curves are at least real data, and the empty target
shows the case.

## Before and after

A temporary probe wrote 14340 results before and after, with default features and with `linalg`: the two
warp functions on random input, landmarks of smooth and noisy curves, and every public caller, on
seven grids (three even, four uneven) with 31 and 60 points. The counts are the same with both feature sets.

| Results | Number | Invalid before | Changed | Changed though valid before |
|---|---|---|---|---|
| `psi_to_gam`, random ψ | 5000 | 1193 | 1193 | 0 |
| `normalize_warp`, random input | 5000 | 737 | 737 | 0 |
| Detected landmarks and registrations (no exact zeros) | 336 | 0 | 0 | 0 |
| `JfpcaModel::principal_directions`, warps | 420 | 98 | 98 | 0 |
| `horiz_fpca`, `eigenfunctions_gam` | 112 | 2 | 2 | 0 |
| `elastic_pcr`, joint, fitted values | 28 | – | 1 | 1 |
| All other callers | 3444 | 0 | 0 | 0 |

No warp is invalid afterwards. "Invalid" means that it decreases or leaves the domain.

**Callers of `psi_to_gam`** (counted with temporary logging)

| Caller | Decreasing warps in the probe | Effect of the fix |
|---|---|---|
| `bayesian_align_pair` | 613 of 1199 | none, `normalize_warp` follows |
| Gauss models, phase tolerance band | 15 of 1120, 232 of 7840 | none, same reason |
| geodesics, `warp_statistics` | 0 | none, same reason |
| `principal_directions` | 98 of 420 | returned warp corrected |
| `horiz_fpca` | 5 of 588 | `eigenfunctions_gam` corrected; scores unchanged |
| `joint_fpca`, search for `balance_c` | 100 of 25494 | can change `balance_c` slightly |
| Karcher mean (`sqrt_mean_inverse`) | 0 of 336 | see below |
| curve-shape model interval (`draw_warp`) | not probed | warp corrected before it is inverted |

- **`elastic_pcr` case:** noisy curves on the grid with a gap. `balance_c` goes from 3.3241 to 3.3208 and
  the fitted values change by up to 0.0009. With the fix switched off by a temporary flag the old values come back, so the
  decreasing warps are the only cause.
- **Karcher mean:** a second run on 400 random sets of 2 to 5 curves. In 2 sets the mean warp decreased, by at
  most 0.0014. No mean, warp, `balance_c` or score changed, not even in the last bit: the warp is
  inverted at the grid points, and none of them fell into the dip. In principle a mean can change if one does.

## Tests

`tests/landmark_and_warp_fixes.rs`, 14 tests. On the old code 11 failed. One of them,
`sign_changes_between_grid_points_keep_their_bits`, failed because I had miscounted the expected
crossings (5, not 6). The 3 that passed check behaviour that stays: zeros without a sign change, valid
registrations, and finding 3.

**Conflicts with existing tests:** none. No existing test was edited.

## New findings, not fixed

1. seasonal/mod.rs:434 `find_peaks_1d`: a peak or valley whose highest value occurs at two or more
   neighbouring points is not found, so `detect_landmarks` misses it. Same kind of error as finding 1.
2. landmark.rs `detect_inflections`: on straight parts the second derivative is rounding error and gives false
   inflections. They existed before; now there can be more, because sign changes across exact zeros
   count: 14 instead of 8 for the line 0.3 t + 0.1 on 101 points, 27 instead of 18 for a piecewise linear curve
   (computed with a Python copy of both rules). Documented. A threshold would remove them but
   also change landmarks that are found today.
3. warping.rs `psi_to_gam`: if ∫ψ² is below 1e-10, the warp ends below 1, because the range is
   not taken smaller than 1e-10. Not relevant for ψ of unit norm.
4. warping.rs `psi_to_gam`: Simpson's rule is a poor choice for rough ψ. About half of the
   proposals in `bayesian_align_pair` have a flat piece where ψ is not 0. The trapezoidal rule would avoid it but
   change valid results.

## Gates

Code commit ee0d19d9, run on the final code.

| Gate | Result |
|---|---|
| `cargo test -p fdars-core --no-fail-fast` (lib, all integration files, doc tests) | 5053 passed, 0 failed, 17 ignored; lib alone 3739 passed |
| the same with `--features linalg` | 5069 passed, 0 failed, 14 ignored; lib alone 3746 passed |
| `cargo fmt --check`, clippy `--all-targets --features linalg,parallel -D warnings` | clean |
| `cargo doc` with warnings as errors (`linalg,parallel,serde`) | clean |
| `cargo check --features serde`; Rust 1.81 `check --lib` | compile |
| pmat gate | exits 1; nothing in `fdars-core`, 36 findings in `benchmarks/` and `validation/`, which CI does not see |

Not run: Rust 1.87 with `linalg`, `--no-default-features`, WASM, a benchmark. The new work in the warp functions is linear in the
number of points.
