---
quick_id: 261224-orr
issue: 123
status: complete
---
# Summary: GH #123, options of the decompositions

## Items

| # | Real? | Before | Now |
|---|---|---|---|
| 1 `trend_method` | yes | always LOESS | "loess" (same bits), "spline", "linear", "polynomial(d)", "auto"; other names: NaN or error |
| 2 `bandwidth` | yes | raised to 0.3 without notice | same result, documented, with an example for a narrower trend |
| 3 `l_window` | yes | ignored | `Some(w)`: LOESS over `w` points as in R; `None`: same bits, no such step |
| 4 others | docs only | see below | documented |

## Decisions

- **"spline"** was documented when the function was added and fdars-r still offers it, but it always gave LOESS. It is a
  least-squares cubic spline with `ceil(1 / bandwidth)` pieces. GCV would choose a spline that follows the season.
- **Bandwidth below 0.3:** no new API. Removing a narrow LOESS trend first and adding both trends does it (trend error 0.05
  instead of 0.26 for 60 periods). With 3 periods a bandwidth of 0.1 removes the season as well.
- **Default of `l_window`:** R uses `nextodd(period)`, we use no LOESS step (R's `l.window = 3`). Changing it would change
  every default result. New field `StlResult::l_window`.

## Evidence

- `tests/decomposition_options.rs`: 9 tests, 6 failed on b9c697e3. The other 3 pin the limit 0.3, the reconstruction and NaN curves.
- R 4.6.2: the spline equals `lm(y ~ bs(..))` to 1e-10. STL equals `stl` to 1e-10 away from the ends for `l.window` 3, 7, 25 and
  41 (period 7, one inner iteration).
- Default STL against R (`s.window = 7`, `s.degree = 1`, `l.window = 13`, jumps 1), rms of the seasonal part: `nottem` 0.29 (sd of the
  seasonal part 8.3), 0.044 without the first and last 3 periods, 0.020 there with `l_window = Some(13)`. Largest difference 2.7, at an end.
- 7176 results before and after have the same bits (all detrending functions, both decompositions with "loess", STL without `l_window`).

## Not fixed

- STL: cut-off windows at the ends, and `period + 1` points in the moving averages for an even period (measured against R).
- STL: `robust` has no effect with one outer iteration (measured; documented).
- `lomb_scargle`: the automatic grid stops at 10000 frequencies. 12000 values are searched up to 0.208 instead of 0.5, and a
  period of 2.5 is reported as 50 (measured; documented).
- `ssa`: one given group leaves the other empty (measured; documented).
- `analyze_peak_timing` and `classify_seasonality` use the peaks of the first curve only (first measured, second read; documented).
- `detrend_diff` with order 2 returns the data as the trend (read).
- Unused internal parameters `_k` (`auto_group_ssa_components`), `_n_data` (`lomb_scargle_fap`) and field `_mean_amp`: no
  effect for users. Existing tests call the first two (read).

## Commit and gates

Commit 88f6c653. On the final code: fmt, clippy (all targets, `linalg,parallel`), all lib and integration tests (`linalg`: 4643,
default: 4628, 0 failed), doc tests (548 and 549), rustdoc with `-D warnings`, `serde` check, Rust 1.81 check, pmat (no finding in
`fdars-core`; the 36 others are in `benchmarks/` and `validation/`).
