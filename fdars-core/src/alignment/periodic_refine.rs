//! Shared helpers for sub-sample (fractional) start-point refinement of
//! closed / periodic curves (GH #92, #95).
//!
//! * [`periodic_spline_shift`] restarts a periodic sample sequence at a real
//!   sample offset by periodic cubic-spline interpolation.
//! * [`golden_offset_search`] is the golden-section search of the offset
//!   `δ ∈ (−1, 1)` samples around the best integer start point.
//!
//! Used by the R^d closed-contour path (`curve_shape`,
//! `CurveShapeConfig::seed_refine`) and the 1-D closed path (`closed`,
//! `ClosedAlignConfig::seed_refine`).

/// Width (samples) of the final golden-section bracket of the start offset.
pub(crate) const SEED_REFINE_TOL: f64 = 1e-3;

/// Solve the cyclic tridiagonal system `M_{i−1} + 4 M_i + M_{i+1} = r_i`
/// (indices mod `n`, `n ≥ 3`) by the Sherman–Morrison correction of the
/// Thomas algorithm (Numerical Recipes `cyclic`).
fn solve_cyclic_141(r: &[f64]) -> Vec<f64> {
    let n = r.len();
    // A = T + u vᵀ with γ = −4: T has diagonal 4 except T₀₀ = 8, T_{n−1,n−1} = 4 + 1/4;
    // u = (γ, 0, …, 0, 1), v = (1, 0, …, 0, 1/γ).
    let gamma = -4.0;
    let mut diag = vec![4.0; n];
    diag[0] = 4.0 - gamma;
    diag[n - 1] = 4.0 - 1.0 / gamma;
    let thomas = |rhs: &[f64]| -> Vec<f64> {
        let mut c = vec![0.0; n];
        let mut x = vec![0.0; n];
        c[0] = 1.0 / diag[0];
        x[0] = rhs[0] / diag[0];
        for i in 1..n {
            let den = diag[i] - c[i - 1];
            c[i] = 1.0 / den;
            x[i] = (rhs[i] - x[i - 1]) / den;
        }
        for i in (0..n - 1).rev() {
            x[i] -= c[i] * x[i + 1];
        }
        x
    };
    let mut x = thomas(r);
    let mut u = vec![0.0; n];
    u[0] = gamma;
    u[n - 1] = 1.0;
    let z = thomas(&u);
    let fact = (x[0] + x[n - 1] / gamma) / (1.0 + z[0] + z[n - 1] / gamma);
    for (xi, zi) in x.iter_mut().zip(&z) {
        *xi -= fact * zi;
    }
    x
}

/// Restart the periodic sequence `y` (period `p = y.len()`, unit sample
/// spacing) at a real offset: output sample `j` is the periodic cubic-spline
/// interpolant of `y` at position `j − tau` (mod `p`). Linear interpolation
/// when `p < 3`. For integer `tau` the result equals the exact circular shift
/// up to rounding.
pub(crate) fn periodic_spline_shift(y: &[f64], tau: f64) -> Vec<f64> {
    let p = y.len();
    if p == 0 {
        return Vec::new();
    }
    let pf = p as f64;
    let second = if p >= 3 {
        let r: Vec<f64> = (0..p)
            .map(|i| 6.0 * (y[(i + 1) % p] - 2.0 * y[i] + y[(i + p - 1) % p]))
            .collect();
        solve_cyclic_141(&r)
    } else {
        vec![0.0; p]
    };
    (0..p)
        .map(|j| {
            let x = (j as f64 - tau).rem_euclid(pf);
            let i0 = (x.floor() as usize).min(p - 1);
            let u = x - i0 as f64;
            let i1 = (i0 + 1) % p;
            let w = 1.0 - u;
            w * y[i0]
                + u * y[i1]
                + ((w * w * w - w) * second[i0] + (u * u * u - u) * second[i1]) / 6.0
        })
        .collect()
}

/// Golden-section search of the start offset `δ ∈ (−1, 1)` samples down to a
/// bracket of [`SEED_REFINE_TOL`] (the `curve_shape` refinement, GH #92).
/// `eval(δ)` runs one full fixed-offset alignment; `dist` reads its
/// objective. Returns the best *evaluated* candidate (first minimum in
/// evaluation order); the caller accepts it only if it strictly beats the
/// integer-start result.
pub(crate) fn golden_offset_search<T, E, D>(mut eval: E, dist: D) -> T
where
    T: Clone,
    E: FnMut(f64) -> T,
    D: Fn(&T) -> f64,
{
    golden_section_in(&mut eval, &dist, -1.0, 1.0)
}

/// Grid spacing (samples) of the pre-scan in [`grid_golden_offset_search`].
pub(crate) const SEED_REFINE_GRID: f64 = 0.25;

/// Grid pre-scan + golden-section search of the start offset `δ ∈ (−1, 1)`
/// (the 1-D closed refinement, GH #95). The 1-D elastic objective is
/// multimodal in `δ` at the sub-sample scale (the free warp partly absorbs a
/// shift, leaving secondary minima ≈ 0.8 samples from the true one), so a
/// plain golden section over `(−1, 1)` can lock onto the wrong basin. The
/// offsets `±0.125, ±0.375, ±0.625, ±0.875` are evaluated first; `δ = 0` (the
/// integer result, objective `d0`) competes without being re-evaluated. A
/// golden section then searches `[c − 0.25, c + 0.25] ∩ [−1, 1]` around the
/// best grid offset `c`. Returns the best evaluated candidate, or `None` if
/// none beats `d0` (the caller then keeps the integer result).
pub(crate) fn grid_golden_offset_search<T, E, D>(mut eval: E, dist: D, d0: f64) -> Option<T>
where
    T: Clone,
    E: FnMut(f64) -> T,
    D: Fn(&T) -> f64,
{
    let mut best: Option<T> = None;
    let mut best_d = d0;
    let mut centre = 0.0f64;
    for i in 0..8 {
        let delta = -0.875 + SEED_REFINE_GRID * i as f64;
        let c = eval(delta);
        let d = dist(&c);
        if d < best_d {
            best_d = d;
            centre = delta;
            best = Some(c);
        }
    }
    let lo = (centre - SEED_REFINE_GRID).max(-1.0);
    let hi = (centre + SEED_REFINE_GRID).min(1.0);
    let c = golden_section_in(&mut eval, &dist, lo, hi);
    if dist(&c) < best_d {
        best = Some(c);
    }
    best
}

/// Golden-section minimisation of `dist(eval(δ))` over `[lo, hi]` down to a
/// bracket of [`SEED_REFINE_TOL`]; returns the best evaluated candidate.
fn golden_section_in<T, E, D>(eval: &mut E, dist: &D, lo: f64, hi: f64) -> T
where
    T: Clone,
    E: FnMut(f64) -> T,
    D: Fn(&T) -> f64,
{
    let ratio = 0.5 * (5.0f64.sqrt() - 1.0);
    let (mut lo, mut hi) = (lo, hi);
    let mut x1 = hi - ratio * (hi - lo);
    let mut x2 = lo + ratio * (hi - lo);
    let (mut c1, mut c2) = (eval(x1), eval(x2));
    let keep = |c: &T, found: &mut T| {
        if dist(c) < dist(found) {
            *found = c.clone();
        }
    };
    let mut found = c1.clone();
    keep(&c2, &mut found);
    while hi - lo > SEED_REFINE_TOL {
        if dist(&c1) <= dist(&c2) {
            hi = x2;
            x2 = x1;
            c2 = c1;
            x1 = hi - ratio * (hi - lo);
            c1 = eval(x1);
            keep(&c1, &mut found);
        } else {
            lo = x1;
            x1 = x2;
            c1 = c2;
            x2 = lo + ratio * (hi - lo);
            c2 = eval(x2);
            keep(&c2, &mut found);
        }
    }
    found
}
