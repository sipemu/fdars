---
quick_id: 261221-w0n
issue: 110
status: complete
commits:
  - 219139b1 fix(quick-261221-w0n): spline_interpolate builds a true not-a-knot interpolant
---
# Summary: Fix #110 spline_interpolate true interpolant

## What changed
- `spline_interpolate` and `spline_interpolate_with_policy` (fdars-core/src/helpers.rs) now share a
  private `SplineInterpolator`: clamped not-a-knot knots identical to SciPy
  `make_interp_spline(x, y, k=order-1)` default (odd degree: interior knots = sites
  `x[(d+1)/2 .. m-(d+1)/2]`; even degree: midpoints; order 1: step function), Cox-de Boor
  evaluation of the `order` non-zero basis functions, and a banded LU (no pivoting; collocation
  matrix is totally positive) factorised once and reused per curve. Replaces SVD pinv.
- Knot choice deviates from the issue's suggestion (de Boor knot averaging) in favour of
  SciPy's not-a-knot: both satisfy Schoenberg-Whitney, they coincide on uniform grids, and
  not-a-knot is the standard cubic interpolant (= `CubicSpline` default) with an independent
  reference. R `spline(method="fmm")` uses a different end condition, so it was not used.
- Signatures unchanged. New error: `argvals` must be strictly increasing and finite
  (`InvalidParameter { parameter: "argvals" }`). Doc order mapping corrected
  (old docs said 1 = linear, 2 = quadratic; the B-spline convention is order = degree + 1).
- Output values of both functions change (bug fix). No other crate code calls them (only
  re-exports in lib.rs; external pyfda wrapper `fdars.represent.spline_interpolate`), so no
  caller relied on the old smoothing behaviour. `basis::bspline` untouched.

## Tests (helpers::tests)
- identity matrix interpolated exactly (<1e-10), orders 1-5, uniform + GH #110 non-uniform grid
- GH #110 growth-curve repro: no blow-up, output stays within data range for orders 1-5; exact at sites
- polynomial reproduction up to degree order-1 on an irregular grid (<1e-10)
- SciPy 1.17.1 `make_interp_spline` reference values (2 curves x orders 1-5 x 8 points, rel 1e-10; order 4 = CubicSpline)
- non-increasing / NaN argvals rejected; with_policy bit-identical to plain on in-range queries
- all pre-existing spline_interpolate / with_policy tests pass unchanged

## Gates
- `cargo test -p fdars-core --lib spline` 67/67, `--lib helpers::tests` 61/61, doctest OK
- `cargo clippy -p fdars-core --all-targets --features linalg,parallel -- -D warnings` clean
- cargo fmt applied
