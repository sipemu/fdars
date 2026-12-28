//! Landmark-based registration for functional data.
//!
//! Aligns curves by mapping identified features (peaks, valleys, zero-crossings,
//! inflection points) to common target positions. Uses monotone cubic Hermite
//! interpolation (Fritsch-Carlson) to build smooth, monotone warping functions.
//!
//! - [`detect_landmarks`] — Detect features in a single curve
//! - [`landmark_register`] — Register curves given known landmark positions
//! - [`detect_and_register`] — Convenience: detect landmarks then register
//! - [`try_landmark_register`] / [`try_detect_and_register`] — Fallible variants that
//!   reject inconsistent input, and curves without landmarks, with an [`FdarError`] instead of
//!   returning NaN or unregistered curves

use crate::alignment::reparameterize_curve_unchecked;
use crate::error::FdarError;
use crate::helpers::linear_interp;
use crate::linalg::check_finite_input;
use crate::matrix::FdMatrix;
use crate::new_data::nan_matrix;
use crate::seasonal::{find_peaks_1d, middle_time, prominent_peaks};
use crate::utility::check_length;

/// Kind of landmark feature to detect.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum LandmarkKind {
    /// Local maximum. If the highest value occurs at several neighbouring points, they are one peak in
    /// the middle between the first and the last of them (in time). A flat part that rises further
    /// on one side, or that reaches the start or the end of the curve, is no peak.
    ///
    /// Rounding errors can split such a flat top into several peaks with almost no prominence. With a
    /// `min_prominence` above the rounding errors it is found as one peak.
    Peak,
    /// Local minimum, by the same rules as [`Peak`](Self::Peak).
    Valley,
    /// Sign change, interpolated linearly between two points. If the curve is exactly 0 between
    /// opposite signs, it is one crossing: at the point that is 0, or in the middle between the
    /// first and the last zero of a run. A zero without a sign change, or at an end of the curve,
    /// is not a crossing.
    ZeroCrossing,
    /// Inflection point: sign change of the second derivative, by the same rules as
    /// [`ZeroCrossing`](Self::ZeroCrossing). A straight part between a convex and a concave one is
    /// one inflection in its middle.
    ///
    /// The second derivative counts as 0 where it is not larger than the rounding errors of the curve
    /// and the grid, as on straight parts. If a curve is small compared with its distance from 0, or a
    /// step compared with the time, this can hold everywhere, and no inflection is found.
    Inflection,
    /// User-specified landmark (not auto-detected).
    Custom,
}

/// A detected landmark on a curve.
#[derive(Debug, Clone, PartialEq)]
pub struct Landmark {
    /// Position on the domain (t-value).
    pub position: f64,
    /// Kind of feature.
    pub kind: LandmarkKind,
    /// Curve value at the landmark.
    pub value: f64,
    /// Feature strength (prominence for peaks/valleys, 0.0 for others).
    pub prominence: f64,
}

/// Result of landmark registration.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct LandmarkResult {
    /// Registered (aligned) curves (n × m).
    pub registered: FdMatrix,
    /// Warping functions (n × m).
    pub gammas: FdMatrix,
    /// Detected landmarks per curve.
    pub landmarks: Vec<Vec<Landmark>>,
    /// Common target landmark positions. [`detect_and_register`] leaves it empty if it registered
    /// no curve.
    pub target_landmarks: Vec<f64>,
}

// ─── Landmark Detection ─────────────────────────────────────────────────────

/// Detect landmarks of a given kind in a single curve.
///
/// # Arguments
/// * `curve` — Curve values (length m)
/// * `argvals` — Evaluation points (length m)
/// * `kind` — Type of landmark to detect
/// * `min_prominence` — Minimum prominence to keep a peak/valley (ignored for other kinds)
///
/// # Returns
/// Vector of detected landmarks, sorted by position.
///
/// For input that [`try_detect_landmarks`] rejects the vector is empty, as for a curve without
/// landmarks. Use [`try_detect_landmarks`] to tell the two apart.
pub fn detect_landmarks(
    curve: &[f64],
    argvals: &[f64],
    kind: LandmarkKind,
    min_prominence: f64,
) -> Vec<Landmark> {
    try_detect_landmarks(curve, argvals, kind, min_prominence).unwrap_or_default()
}

/// Fallible counterpart of [`detect_landmarks`]: same landmarks on valid input.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if `curve` has fewer than 3 values (4 for
///   [`LandmarkKind::Inflection`]) or `argvals` another length.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite, `argvals` is not strictly
///   increasing, `min_prominence` is NaN, or `kind` is [`LandmarkKind::Custom`] (custom landmarks
///   are given by the user and cannot be detected).
///
/// # Examples
///
/// ```
/// use fdars_core::landmark::{detect_landmarks, try_detect_landmarks, LandmarkKind};
///
/// let t = [0.0, 0.25, 0.5, 0.75, 1.0];
/// let curve = [0.0, 1.0, 3.0, 1.0, 0.0];
/// let peaks = try_detect_landmarks(&curve, &t, LandmarkKind::Peak, 0.1).unwrap();
/// assert_eq!(peaks[0].position, 0.5);
///
/// // No peaks, because the input is wrong.
/// assert!(detect_landmarks(&curve, &t[..4], LandmarkKind::Peak, 0.1).is_empty());
/// assert!(try_detect_landmarks(&curve, &t[..4], LandmarkKind::Peak, 0.1).is_err());
/// ```
pub fn try_detect_landmarks(
    curve: &[f64],
    argvals: &[f64],
    kind: LandmarkKind,
    min_prominence: f64,
) -> Result<Vec<Landmark>, FdarError> {
    let m = curve.len();
    let min_points = if kind == LandmarkKind::Inflection {
        4
    } else {
        3
    };
    if m < min_points {
        return Err(FdarError::InvalidDimension {
            parameter: "curve",
            expected: format!("at least {min_points} values"),
            actual: m.to_string(),
        });
    }
    check_length(argvals.len(), m, "argvals")?;
    check_sorted_finite(argvals, "argvals", "argvals")?;
    check_finite_input(curve, "curve")?;
    check_prominence(min_prominence)?;
    if kind == LandmarkKind::Custom {
        return Err(custom_kind_error());
    }
    Ok(detect_unchecked(curve, argvals, kind, min_prominence))
}

fn custom_kind_error() -> FdarError {
    FdarError::InvalidParameter {
        parameter: "kind",
        message: "custom landmarks cannot be detected".to_string(),
    }
}

/// Require a prominence that is not NaN.
fn check_prominence(min_prominence: f64) -> Result<(), FdarError> {
    if !min_prominence.is_nan() {
        return Ok(());
    }
    Err(FdarError::InvalidParameter {
        parameter: "min_prominence",
        message: "must not be NaN".to_string(),
    })
}

fn detect_unchecked(
    curve: &[f64],
    argvals: &[f64],
    kind: LandmarkKind,
    min_prominence: f64,
) -> Vec<Landmark> {
    if curve.len() < 3 {
        return Vec::new();
    }
    match kind {
        LandmarkKind::Peak => detect_peaks(curve, argvals, min_prominence),
        LandmarkKind::Valley => detect_valleys(curve, argvals, min_prominence),
        LandmarkKind::ZeroCrossing => detect_zero_crossings(curve, argvals),
        LandmarkKind::Inflection => detect_inflections(curve, argvals),
        LandmarkKind::Custom => Vec::new(), // Custom landmarks are user-supplied
    }
}

fn detect_peaks(curve: &[f64], argvals: &[f64], min_prominence: f64) -> Vec<Landmark> {
    prominent_peaks(curve, &find_peaks_1d(curve, 1), 1.0, Some(min_prominence))
        .into_iter()
        .map(|top| Landmark {
            position: middle_time(argvals, top.first, top.last),
            kind: LandmarkKind::Peak,
            value: curve[top.first],
            prominence: top.prominence,
        })
        .collect()
}

fn detect_valleys(curve: &[f64], argvals: &[f64], min_prominence: f64) -> Vec<Landmark> {
    // Negate curve, detect peaks, then negate back
    let negated: Vec<f64> = curve.iter().map(|&v| -v).collect();
    detect_peaks(&negated, argvals, min_prominence)
        .into_iter()
        .map(|peak| Landmark {
            kind: LandmarkKind::Valley,
            value: -peak.value,
            ..peak
        })
        .collect()
}

/// Positions where `values` change sign, in order, each with the indices of the two nonzero values
/// around it.
///
/// Between two neighbouring points the position is interpolated linearly. If the values between
/// the opposite signs are exactly 0, it is the point of the zero, or the middle (in time) between
/// the first and the last zero of a run. Zeros between equal signs or at the ends are no change.
fn sign_changes(values: &[f64], argvals: &[f64]) -> Vec<(f64, usize, usize)> {
    let mut changes = Vec::new();
    let mut last_nonzero: Option<usize> = None;
    for (i, &v) in values.iter().enumerate() {
        if v == 0.0 {
            continue;
        }
        if let Some(p) = last_nonzero {
            if (values[p] > 0.0) != (v > 0.0) {
                let position = if p + 1 == i {
                    let frac = values[p].abs() / (values[p].abs() + v.abs());
                    argvals[p] + frac * (argvals[i] - argvals[p])
                } else if p + 2 == i {
                    argvals[p + 1]
                } else {
                    argvals[p + 1] + 0.5 * (argvals[i - 1] - argvals[p + 1])
                };
                changes.push((position, p, i));
            }
        }
        last_nonzero = Some(i);
    }
    changes
}

fn detect_zero_crossings(curve: &[f64], argvals: &[f64]) -> Vec<Landmark> {
    sign_changes(curve, argvals)
        .into_iter()
        .map(|(position, _, _)| Landmark {
            position,
            kind: LandmarkKind::ZeroCrossing,
            value: 0.0,
            prominence: 0.0,
        })
        .collect()
}

/// Second derivative by central differences, 0 at the two ends.
fn second_derivative(curve: &[f64], argvals: &[f64]) -> Vec<f64> {
    let m = curve.len();
    let mut d2 = vec![0.0; m];
    for i in 1..(m - 1) {
        let h1 = argvals[i] - argvals[i - 1];
        let h2 = argvals[i + 1] - argvals[i];
        d2[i] = 2.0
            * (curve[i + 1] / (h2 * (h1 + h2)) - curve[i] / (h1 * h2)
                + curve[i - 1] / (h1 * (h1 + h2)));
    }
    d2
}

/// The second derivative `d2`, with 0 where it is not larger than its rounding error.
///
/// The error is that of the difference if the values of the curve and the points are known up to
/// rounding: relative to the three values, and for the points relative to the largest time (a point moved
/// by δ changes the curve by δ times its slope). In 147000 straight lines, computed in seven ways on seven
/// kinds of grids, the second derivative was at most 1.75 times the error for one unit in the last place.
fn without_rounding_errors(d2: &[f64], curve: &[f64], argvals: &[f64]) -> Vec<f64> {
    const LAST_PLACES: f64 = 2.0;

    let m = curve.len();
    let largest_time = argvals[0].abs().max(argvals[m - 1].abs());
    let mut known = d2.to_vec();
    for i in 1..(m - 1) {
        let h1 = argvals[i] - argvals[i - 1];
        let h2 = argvals[i + 1] - argvals[i];
        let from_values = curve[i + 1].abs() / (h2 * (h1 + h2))
            + curve[i].abs() / (h1 * h2)
            + curve[i - 1].abs() / (h1 * (h1 + h2));
        let slope_before = ((curve[i] - curve[i - 1]) / h1).abs();
        let slope_after = ((curve[i + 1] - curve[i]) / h2).abs();
        let from_points = slope_before.max(slope_after) * (largest_time / (h1 * h2));
        let error = 2.0 * LAST_PLACES * f64::EPSILON * (from_values + from_points);
        // Without a finite error nothing can be said about the value.
        if error.is_finite() && d2[i].abs() <= error {
            known[i] = 0.0;
        }
    }
    known
}

fn detect_inflections(curve: &[f64], argvals: &[f64]) -> Vec<Landmark> {
    let m = curve.len();
    if m < 4 {
        return Vec::new();
    }
    let d2 = second_derivative(curve, argvals);
    // It is not known at the two ends.
    let interior = 1..m - 1;
    let argvals_inside = &argvals[interior.clone()];
    let known = without_rounding_errors(&d2, curve, argvals);
    sign_changes(&known[interior.clone()], argvals_inside)
        .into_iter()
        .map(|(middle, before, after)| {
            if after != before + 2 {
                return (middle, before, after);
            }
            // One value between them: the sign change is beside its point, whatever its sign.
            let d2_inside = &d2[interior.clone()][before..=after];
            let (position, i, next) = sign_changes(d2_inside, &argvals_inside[before..=after])[0];
            (position, before + i, before + next)
        })
        .map(|(t, before, after)| {
            let (i, next) = (before + 1, after + 1);
            let value = if next == i + 1 {
                // Interpolate curve value at the inflection point
                curve[i]
                    + (curve[i + 1] - curve[i]) * (t - argvals[i]) / (argvals[i + 1] - argvals[i])
            } else {
                linear_interp(argvals, curve, t)
            };
            Landmark {
                position: t,
                kind: LandmarkKind::Inflection,
                value,
                prominence: 0.0,
            }
        })
        .collect()
}

// ─── Monotone Cubic Hermite Interpolation (Fritsch-Carlson) ─────────────────

/// Fritsch-Carlson monotonicity adjustment of tangent slopes.
///
/// For each interval, if the secant is near-zero both tangents are zeroed;
/// otherwise clamps (α²+β²) ≤ 9 to guarantee monotonicity.
fn fritsch_carlson_fix(delta: &[f64], d: &mut [f64]) {
    for i in 0..delta.len() {
        if delta[i].abs() < 1e-15 {
            d[i] = 0.0;
            d[i + 1] = 0.0;
        } else {
            let alpha = d[i] / delta[i];
            let beta = d[i + 1] / delta[i];
            let s2 = alpha * alpha + beta * beta;
            if s2 > 9.0 {
                let tau = 3.0 / s2.sqrt();
                d[i] = tau * alpha * delta[i];
                d[i + 1] = tau * beta * delta[i];
            }
        }
    }
}

/// Whether two neighbouring knots at the distance `h` are the same up to rounding errors, compared with the
/// range of all knots, so that the unit of time does not matter (GH #149).
fn knots_coincide(h: f64, x_knots: &[f64]) -> bool {
    let range = (x_knots[x_knots.len() - 1] - x_knots[0]).abs();
    h.abs() < 1e-15 && h.abs() <= 1e-15 * range
}

/// Evaluate the piecewise cubic Hermite interpolant at a single point.
///
/// Binary-searches `x_knots` for the interval, then evaluates
/// the cubic Hermite basis with tangent slopes `d`.
fn hermite_eval(t: f64, x_knots: &[f64], y_knots: &[f64], d: &[f64]) -> f64 {
    let k = x_knots.len();
    let seg = if t <= x_knots[0] {
        0
    } else if t >= x_knots[k - 1] {
        k - 2
    } else {
        match x_knots.binary_search_by(|v| v.partial_cmp(&t).unwrap_or(std::cmp::Ordering::Equal)) {
            Ok(i) => i.min(k - 2),
            Err(i) => (i - 1).min(k - 2),
        }
    };

    let h = x_knots[seg + 1] - x_knots[seg];
    if knots_coincide(h, x_knots) {
        return y_knots[seg];
    }

    let s = (t - x_knots[seg]) / h;
    let h00 = (1.0 + 2.0 * s) * (1.0 - s) * (1.0 - s);
    let h10 = s * (1.0 - s) * (1.0 - s);
    let h01 = s * s * (3.0 - 2.0 * s);
    let h11 = s * s * (s - 1.0);
    h00 * y_knots[seg] + h10 * h * d[seg] + h01 * y_knots[seg + 1] + h11 * h * d[seg + 1]
}

/// Build knot sequences from source/target landmarks, adding domain endpoints.
///
/// Returns `(x_knots, y_knots)` where `x_knots` = target positions, `y_knots` = source positions.
fn build_hermite_knots(
    source: &[f64],
    target: &[f64],
    t0: f64,
    t_end: f64,
) -> (Vec<f64>, Vec<f64>) {
    let mut x_knots = Vec::with_capacity(target.len() + 2);
    let mut y_knots = Vec::with_capacity(source.len() + 2);
    x_knots.push(t0);
    y_knots.push(t0);
    for (&s, &t) in source.iter().zip(target.iter()) {
        if t > t0 && t < t_end {
            x_knots.push(t);
            y_knots.push(s);
        }
    }
    x_knots.push(t_end);
    y_knots.push(t_end);
    (x_knots, y_knots)
}

/// Compute secant slopes and initial tangent slopes for Hermite interpolation.
fn hermite_tangents(x_knots: &[f64], y_knots: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let k = x_knots.len();
    let mut delta = vec![0.0; k - 1];
    for i in 0..(k - 1) {
        let dx = x_knots[i + 1] - x_knots[i];
        delta[i] = if knots_coincide(dx, x_knots) {
            0.0
        } else {
            (y_knots[i + 1] - y_knots[i]) / dx
        };
    }

    let mut d = vec![0.0; k];
    if k == 2 {
        d[0] = delta[0];
        d[1] = delta[0];
    } else {
        d[0] = delta[0];
        d[k - 1] = delta[k - 2];
        for i in 1..(k - 1) {
            d[i] = (delta[i - 1] + delta[i]) / 2.0;
        }
    }

    fritsch_carlson_fix(&delta, &mut d);
    (delta, d)
}

/// Build a monotone warping function that maps source landmarks to target landmarks.
///
/// Uses Fritsch-Carlson monotone cubic Hermite interpolation to ensure the
/// resulting warping function is strictly monotone (a valid diffeomorphism).
fn monotone_landmark_warp(source: &[f64], target: &[f64], argvals: &[f64]) -> Vec<f64> {
    let m = argvals.len();
    if source.is_empty() || source.len() != target.len() {
        return argvals.to_vec();
    }

    let t0 = argvals[0];
    let t_end = argvals[m - 1];

    let (x_knots, y_knots) = build_hermite_knots(source, target, t0, t_end);
    if x_knots.len() < 2 {
        return argvals.to_vec();
    }

    let (_delta, d) = hermite_tangents(&x_knots, &y_knots);

    let mut gamma: Vec<f64> = argvals
        .iter()
        .map(|&t| hermite_eval(t, &x_knots, &y_knots, &d))
        .collect();

    // Post-process: clamp to domain and enforce monotonicity
    gamma[0] = t0;
    gamma[m - 1] = t_end;
    for i in 1..m {
        gamma[i] = gamma[i].clamp(t0, t_end);
        if gamma[i] < gamma[i - 1] {
            gamma[i] = gamma[i - 1];
        }
    }

    gamma
}

// ─── Registration ───────────────────────────────────────────────────────────

/// Compute target landmark positions: use provided values, or mean of per-curve landmarks.
fn compute_target_landmarks(landmarks: &[Vec<f64>], target: Option<&[f64]>, n: usize) -> Vec<f64> {
    if let Some(t) = target {
        return t.to_vec();
    }
    let min_count = landmarks.iter().map(std::vec::Vec::len).min().unwrap_or(0);
    if min_count == 0 {
        return Vec::new();
    }
    let mut mean_pos = vec![0.0; min_count];
    for lm in landmarks {
        for (j, &pos) in lm.iter().take(min_count).enumerate() {
            mean_pos[j] += pos;
        }
    }
    for v in &mut mean_pos {
        *v /= n as f64;
    }
    mean_pos
}

/// Identity warps (n × m) returned where lengths do not match (kept since GH #78).
///
/// The domain is `[argvals[0], argvals[last]]` sampled uniformly at `m`
/// points; this equals `argvals` for a consistent uniform grid. With fewer than
/// two `argvals` the domain falls back to `[0, 1]`.
fn identity_warps(n: usize, m: usize, argvals: &[f64]) -> FdMatrix {
    let (t0, t1) = match (argvals.first(), argvals.last()) {
        (Some(&a), Some(&b)) if argvals.len() >= 2 => (a, b),
        _ => (0.0, 1.0),
    };
    let grid: Vec<f64> = if argvals.len() == m {
        argvals.to_vec()
    } else {
        (0..m)
            .map(|j| {
                if m == 1 {
                    t0
                } else {
                    t0 + (t1 - t0) * j as f64 / (m - 1) as f64
                }
            })
            .collect()
    };
    let mut gammas = FdMatrix::zeros(n, m);
    for (j, &g) in grid.iter().enumerate() {
        for i in 0..n {
            gammas[(i, j)] = g;
        }
    }
    gammas
}

/// Register curves using known landmark positions.
///
/// Builds monotone warping functions that map each curve's landmarks to common
/// target positions, then reparameterizes the curves.
///
/// # Arguments
/// * `data` — Functional data matrix (n × m)
/// * `argvals` — Evaluation points (length m)
/// * `landmarks` — Per-curve landmark positions (n vectors, each with K positions)
/// * `target` — Target landmark positions (K values). If `None`, uses mean positions.
///
/// # Returns
/// [`LandmarkResult`] containing registered curves, warps, and landmark info.
///
/// Invalid input gives a result of the usual shape:
/// * `argvals.len() != m`: the registered curves are NaN, the warps identity
///   warps on the domain `[argvals[0], argvals[last]]`.
/// * `landmarks.len() != n`: **no curve is registered.** The curves are returned
///   unchanged with identity warps, which looks like a valid result; only the
///   length of [`LandmarkResult::landmarks`] tells. [`try_landmark_register`]
///   returns an error.
/// * Other input that [`try_landmark_register`] rejects: registered curves and
///   warps are NaN.
///
/// A NaN in a curve stays in this curve. Prefer [`try_landmark_register`],
/// which returns a contextual [`FdarError`] instead and gives the same result
/// on valid input. It is the candidate to replace this function at 1.0.
///
/// # Examples
///
/// ```
/// use fdars_core::landmark::landmark_register;
/// use fdars_core::FdMatrix;
///
/// // Peaks at 0.3 and 0.6, moved to 0.5.
/// let t: Vec<f64> = (0..101).map(|j| j as f64 / 100.0).collect();
/// let f = |t: f64, c: f64| (-((t - c) / 0.1).powi(2)).exp();
/// let values = t.iter().flat_map(|&t| [f(t, 0.3), f(t, 0.6)]).collect();
/// let data = FdMatrix::from_column_major(values, 2, 101).unwrap();
/// let r = landmark_register(&data, &t, &[vec![0.3], vec![0.6]], Some(&[0.5]));
/// for i in 0..2 {
///     assert!((r.registered[(i, 50)] - 1.0).abs() < 1e-9);
///     assert!((0..101).all(|j| r.registered[(i, j)] <= r.registered[(i, 50)]));
/// }
/// ```
pub fn landmark_register(
    data: &FdMatrix,
    argvals: &[f64],
    landmarks: &[Vec<f64>],
    target: Option<&[f64]>,
) -> LandmarkResult {
    try_landmark_register(data, argvals, landmarks, target).unwrap_or_else(|_| {
        let (registered, gammas) = invalid_registration(data, argvals, landmarks.len());
        LandmarkResult {
            registered,
            gammas,
            landmarks: landmarks.iter().map(|lm| custom_landmarks(lm)).collect(),
            target_landmarks: target.unwrap_or(&[]).to_vec(),
        }
    })
}

/// Registered curves and warps for invalid input with landmarks of `n_landmarks` curves.
fn invalid_registration(
    data: &FdMatrix,
    argvals: &[f64],
    n_landmarks: usize,
) -> (FdMatrix, FdMatrix) {
    let (n, m) = data.shape();
    if argvals.len() != m {
        (nan_matrix(n, m), identity_warps(n, m, argvals))
    } else if n_landmarks != n {
        (data.clone(), identity_warps(n, m, argvals))
    } else {
        (nan_matrix(n, m), nan_matrix(n, m))
    }
}

/// User-given landmark positions as [`Landmark`]s.
fn custom_landmarks(positions: &[f64]) -> Vec<Landmark> {
    let landmark = |&position: &f64| Landmark {
        position,
        kind: LandmarkKind::Custom,
        value: 0.0,
        prominence: 0.0,
    };
    positions.iter().map(landmark).collect()
}

/// [`landmark_register`] without input checks. The curves may have different numbers of landmarks.
fn register_unchecked(
    data: &FdMatrix,
    argvals: &[f64],
    landmarks: &[Vec<f64>],
    target: Option<&[f64]>,
) -> LandmarkResult {
    let (n, m) = data.shape();
    let target_pos = compute_target_landmarks(landmarks, target, n);

    let k = target_pos.len();

    // Build warping functions and register
    let mut registered = FdMatrix::zeros(n, m);
    let mut gammas = FdMatrix::zeros(n, m);
    let mut landmark_info = Vec::with_capacity(n);

    for i in 0..n {
        let source: Vec<f64> = landmarks[i].iter().take(k).copied().collect();
        let gamma = monotone_landmark_warp(&source, &target_pos, argvals);
        let fi = data.row(i);
        let f_aligned = reparameterize_curve_unchecked(&fi, argvals, &gamma);

        for j in 0..m {
            registered[(i, j)] = f_aligned[j];
            gammas[(i, j)] = gamma[j];
        }

        landmark_info.push(custom_landmarks(&landmarks[i]));
    }

    LandmarkResult {
        registered,
        gammas,
        landmarks: landmark_info,
        target_landmarks: target_pos,
    }
}

/// Detect landmarks and register curves in one step.
///
/// # Arguments
/// * `data` — Functional data matrix (n × m)
/// * `argvals` — Evaluation points (length m)
/// * `kind` — Type of landmark to detect
/// * `min_prominence` — Minimum prominence for peak/valley detection
/// * `expected_count` — Expected number of landmarks per curve (uses first N)
///
/// # Curves without enough landmarks
/// All curves are registered to the same number of landmarks, the smallest number
/// found in any curve, at most `expected_count`. It is the length of
/// [`LandmarkResult::target_landmarks`]; compare it with `expected_count`.
///
/// So **if a single curve has no landmark of this kind, no curve is registered**: the
/// curves are returned unchanged with identity warps, and `target_landmarks` is empty.
/// The curves without landmarks have an empty entry in [`LandmarkResult::landmarks`].
/// [`try_detect_and_register`] returns an error that names the first of them.
///
/// # Returns
/// [`LandmarkResult`] with detected landmarks and registered curves. Empty or
/// non-finite `data`, an invalid `argvals` and a NaN `min_prominence` give NaN curves
/// and no landmarks; the warps are identity warps on the domain of `argvals` if
/// `argvals.len() != m`, and NaN otherwise.
///
/// Prefer [`try_detect_and_register`], which reports such input and curves without
/// landmarks as an [`FdarError`] and gives the same result otherwise. It is the
/// candidate to replace this function at 1.0.
pub fn detect_and_register(
    data: &FdMatrix,
    argvals: &[f64],
    kind: LandmarkKind,
    min_prominence: f64,
    expected_count: usize,
) -> LandmarkResult {
    if check_detection_input(data, argvals, min_prominence).is_err() {
        let (registered, gammas) = invalid_registration(data, argvals, data.nrows());
        return LandmarkResult {
            registered,
            gammas,
            landmarks: Vec::new(),
            target_landmarks: Vec::new(),
        };
    }
    detect_and_register_unchecked(data, argvals, kind, min_prominence, expected_count)
}

/// Checks of the input that [`detect_and_register`] and its fallible version share.
fn check_detection_input(
    data: &FdMatrix,
    argvals: &[f64],
    min_prominence: f64,
) -> Result<(), FdarError> {
    validate_data_argvals(data, argvals)?;
    check_prominence(min_prominence)?;
    check_finite_input(data.as_slice(), "data")
}

/// [`detect_and_register`] without input checks.
fn detect_and_register_unchecked(
    data: &FdMatrix,
    argvals: &[f64],
    kind: LandmarkKind,
    min_prominence: f64,
    expected_count: usize,
) -> LandmarkResult {
    let n = data.nrows();

    // Detect landmarks for each curve
    let mut all_landmarks = Vec::with_capacity(n);
    let mut all_positions = Vec::with_capacity(n);

    for i in 0..n {
        let curve = data.row(i);
        let lms = detect_unchecked(&curve, argvals, kind, min_prominence);
        let positions: Vec<f64> = lms
            .iter()
            .take(expected_count)
            .map(|l| l.position)
            .collect();
        all_positions.push(positions);
        all_landmarks.push(lms);
    }

    // Register using detected positions
    let result = register_unchecked(data, argvals, &all_positions, None);

    LandmarkResult {
        registered: result.registered,
        gammas: result.gammas,
        landmarks: all_landmarks,
        target_landmarks: result.target_landmarks,
    }
}

// ─── Fallible registration ──────────────────────────────────────────────────

/// Check that `data` is non-empty and `argvals` is a finite, strictly
/// increasing grid of length `m`. Returns `(n, m)`.
fn validate_data_argvals(data: &FdMatrix, argvals: &[f64]) -> Result<(usize, usize), FdarError> {
    let (n, m) = data.shape();
    if n == 0 || m == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "at least 1 curve and 1 evaluation point".to_string(),
            actual: format!("{n} x {m}"),
        });
    }
    if argvals.len() != m {
        return Err(FdarError::InvalidDimension {
            parameter: "argvals",
            expected: format!("{m} (number of columns of data)"),
            actual: argvals.len().to_string(),
        });
    }
    check_sorted_finite(argvals, "argvals", "argvals")?;
    Ok((n, m))
}

/// Check that `values` are finite and strictly increasing. `what` names the
/// offending vector in the error message (e.g. `"landmarks of curve 3"`).
fn check_sorted_finite(
    values: &[f64],
    parameter: &'static str,
    what: &str,
) -> Result<(), FdarError> {
    if let Some(j) = values.iter().position(|v| !v.is_finite()) {
        return Err(FdarError::InvalidParameter {
            parameter,
            message: format!("{what}: value at index {j} is not finite ({})", values[j]),
        });
    }
    if let Some(j) = values.windows(2).position(|w| w[1] <= w[0]) {
        return Err(FdarError::InvalidParameter {
            parameter,
            message: format!(
                "{what}: must be strictly increasing, but index {} ({}) <= index {j} ({})",
                j + 1,
                values[j + 1],
                values[j]
            ),
        });
    }
    Ok(())
}

/// Check that finite, strictly increasing `values` lie in `[t0, t1]`.
fn check_in_domain(
    values: &[f64],
    t0: f64,
    t1: f64,
    parameter: &'static str,
    what: &str,
) -> Result<(), FdarError> {
    check_sorted_finite(values, parameter, what)?;
    if let Some(j) = values.iter().position(|&v| v < t0 || v > t1) {
        return Err(FdarError::InvalidParameter {
            parameter,
            message: format!(
                "{what}: value at index {j} ({}) lies outside the domain [{t0}, {t1}]",
                values[j]
            ),
        });
    }
    Ok(())
}

/// Validate the per-curve landmarks and the optional target against the
/// domain `[argvals[0], argvals[m-1]]`.
fn validate_landmarks_target(
    n: usize,
    argvals: &[f64],
    landmarks: &[Vec<f64>],
    target: Option<&[f64]>,
) -> Result<(), FdarError> {
    if landmarks.len() != n {
        return Err(FdarError::InvalidDimension {
            parameter: "landmarks",
            expected: format!("{n} landmark vectors (one per curve)"),
            actual: landmarks.len().to_string(),
        });
    }
    let (t0, t1) = (argvals[0], argvals[argvals.len() - 1]);
    let k = landmarks[0].len();
    for (i, lm) in landmarks.iter().enumerate() {
        if lm.len() != k {
            return Err(FdarError::InvalidDimension {
                parameter: "landmarks",
                expected: format!("{k} landmarks per curve (as for curve 0)"),
                actual: format!("{} landmarks for curve {i}", lm.len()),
            });
        }
        check_in_domain(lm, t0, t1, "landmarks", &format!("landmarks of curve {i}"))?;
    }
    if let Some(t) = target {
        if t.len() != k {
            return Err(FdarError::InvalidDimension {
                parameter: "target",
                expected: format!("{k} (landmarks per curve)"),
                actual: t.len().to_string(),
            });
        }
        check_in_domain(t, t0, t1, "target", "target landmarks")?;
    }
    Ok(())
}

/// Register curves using known landmark positions, rejecting inconsistent input.
///
/// Fallible counterpart of [`landmark_register`]: on valid input it returns
/// exactly the same [`LandmarkResult`] (bit for bit); on inconsistent input it
/// returns an error instead of NaN curves or unchanged curves. This
/// is the candidate to replace [`landmark_register`] at 1.0.
///
/// # Arguments
/// * `data` — Functional data matrix (n × m)
/// * `argvals` — Evaluation points (length m), finite and strictly increasing
/// * `landmarks` — Per-curve landmark positions: n vectors with the same
///   number K of finite, strictly increasing positions in
///   `[argvals[0], argvals[m-1]]`. K = 0 gives identity warps.
/// * `target` — Target landmark positions (K values with the same rules). If
///   `None`, the mean of the per-curve positions is used.
///
/// # Errors
/// * [`FdarError::InvalidDimension`] — `data` is empty (`n == 0` or `m == 0`),
///   `argvals.len() != m`, `landmarks.len() != n`, the curves have different
///   numbers of landmarks (`parameter = "landmarks"`), or `target` does not
///   have K values (`parameter = "target"`).
/// * [`FdarError::InvalidParameter`] — `argvals`, a curve's landmarks or the
///   target contain a non-finite value, are not strictly increasing, or (for
///   landmarks and target) lie outside the domain.
///
/// # Examples
/// ```
/// use fdars_core::landmark::try_landmark_register;
/// use fdars_core::matrix::FdMatrix;
///
/// let m = 51;
/// let t: Vec<f64> = (0..m).map(|j| j as f64 / (m - 1) as f64).collect();
/// // Two bumps peaking at 0.4 and 0.6.
/// let centers = [0.4, 0.6];
/// let mut data = FdMatrix::zeros(2, m);
/// for (i, &c) in centers.iter().enumerate() {
///     for j in 0..m {
///         data[(i, j)] = (-((t[j] - c) / 0.1_f64).powi(2)).exp();
///     }
/// }
/// let landmarks = vec![vec![0.4], vec![0.6]];
/// let res = try_landmark_register(&data, &t, &landmarks, Some(&[0.5])).unwrap();
/// assert_eq!(res.target_landmarks, vec![0.5]);
///
/// // A landmark outside the domain is rejected instead of silently ignored.
/// let bad = vec![vec![0.4], vec![1.5]];
/// assert!(try_landmark_register(&data, &t, &bad, None).is_err());
/// ```
#[must_use = "registration result should not be discarded"]
pub fn try_landmark_register(
    data: &FdMatrix,
    argvals: &[f64],
    landmarks: &[Vec<f64>],
    target: Option<&[f64]>,
) -> Result<LandmarkResult, FdarError> {
    let (n, _m) = validate_data_argvals(data, argvals)?;
    validate_landmarks_target(n, argvals, landmarks, target)?;
    Ok(register_unchecked(data, argvals, landmarks, target))
}

/// Detect landmarks and register curves in one step, rejecting inconsistent input.
///
/// Fallible counterpart of [`detect_and_register`]: on valid input it returns
/// exactly the same [`LandmarkResult`] (bit for bit); inconsistent input is an
/// error instead of NaN curves, and a curve without landmarks is an error instead
/// of curves that are all unregistered. This is the
/// candidate to replace [`detect_and_register`] at 1.0.
///
/// Curves where at least one but fewer than `expected_count` landmarks are detected
/// are handled as in [`detect_and_register`]: only the smallest common number of
/// landmarks is used, which is the length of [`LandmarkResult::target_landmarks`].
///
/// # Arguments
/// * `data` — Functional data matrix (n × m)
/// * `argvals` — Evaluation points (length m), finite and strictly increasing
/// * `kind` — Type of landmark to detect
/// * `min_prominence` — Minimum prominence for peak/valley detection (not NaN)
/// * `expected_count` — Expected number of landmarks per curve (uses first N)
///
/// # Errors
/// * [`FdarError::InvalidDimension`] — `data` is empty or `argvals.len() != m`.
/// * [`FdarError::InvalidParameter`] — `data` or `argvals` contains a non-finite
///   value, `argvals` is not strictly increasing, or `min_prominence` is NaN; if
///   `expected_count > 0` also if a curve has no landmark of this kind
///   (`parameter = "data"`) or `kind` is [`LandmarkKind::Custom`], which cannot be
///   detected.
///
/// # Examples
/// ```
/// use fdars_core::landmark::{try_detect_and_register, LandmarkKind};
/// use fdars_core::matrix::FdMatrix;
///
/// let m = 101;
/// let t: Vec<f64> = (0..m).map(|j| j as f64 / (m - 1) as f64).collect();
/// let mut data = FdMatrix::zeros(3, m);
/// for (i, c) in [0.4, 0.5, 0.6].iter().enumerate() {
///     for j in 0..m {
///         data[(i, j)] = (-((t[j] - c) / 0.1_f64).powi(2)).exp();
///     }
/// }
/// let res = try_detect_and_register(&data, &t, LandmarkKind::Peak, 0.1, 1).unwrap();
/// assert_eq!(res.target_landmarks.len(), 1);
///
/// // argvals of the wrong length is an error.
/// assert!(try_detect_and_register(&data, &t[..50], LandmarkKind::Peak, 0.1, 1).is_err());
/// // So is a curve without the landmark: the bumps never cross 0.
/// assert!(try_detect_and_register(&data, &t, LandmarkKind::ZeroCrossing, 0.0, 1).is_err());
/// ```
#[must_use = "registration result should not be discarded"]
pub fn try_detect_and_register(
    data: &FdMatrix,
    argvals: &[f64],
    kind: LandmarkKind,
    min_prominence: f64,
    expected_count: usize,
) -> Result<LandmarkResult, FdarError> {
    check_detection_input(data, argvals, min_prominence)?;
    if kind == LandmarkKind::Custom && expected_count > 0 {
        return Err(custom_kind_error());
    }
    let result = detect_and_register_unchecked(data, argvals, kind, min_prominence, expected_count);
    match result.landmarks.iter().position(Vec::is_empty) {
        Some(i) if expected_count > 0 => Err(FdarError::InvalidParameter {
            parameter: "data",
            message: format!(
                "no landmark of kind {kind:?} in curve {i}, so no curve is registered"
            ),
        }),
        _ => Ok(result),
    }
}

// ─── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::uniform_grid;
    use std::f64::consts::PI;

    #[test]
    fn test_monotone_warp_identity() {
        let m = 50;
        let t = uniform_grid(m);
        let source = vec![0.25, 0.5, 0.75];
        let target = vec![0.25, 0.5, 0.75]; // same → identity
        let gamma = monotone_landmark_warp(&source, &target, &t);
        for j in 0..m {
            assert!(
                (gamma[j] - t[j]).abs() < 1e-10,
                "Identity warp should give gamma(t)=t at j={j}: got {}",
                gamma[j]
            );
        }
    }

    #[test]
    fn test_monotone_warp_hits_landmarks() {
        let m = 100;
        let t = uniform_grid(m);
        let source = vec![0.3, 0.6];
        let target = vec![0.4, 0.7];
        let gamma = monotone_landmark_warp(&source, &target, &t);

        // gamma(target[k]) should equal source[k] so that f(gamma(t)) moves
        // features from source positions to target positions
        for (&s, &tgt) in source.iter().zip(target.iter()) {
            let idx = (tgt * (m - 1) as f64).round() as usize;
            assert!(
                (gamma[idx] - s).abs() < 0.05,
                "Warp should map target {tgt} to source {s}, got {}",
                gamma[idx]
            );
        }
    }

    #[test]
    fn test_monotone_warp_monotonicity() {
        let m = 100;
        let t = uniform_grid(m);
        // Adversarial: big shifts
        let source = vec![0.2, 0.8];
        let target = vec![0.5, 0.6];
        let gamma = monotone_landmark_warp(&source, &target, &t);
        for j in 1..m {
            assert!(
                gamma[j] >= gamma[j - 1] - 1e-15,
                "Warp must be monotone at j={j}: {} < {}",
                gamma[j],
                gamma[j - 1]
            );
        }
    }

    #[test]
    fn test_monotone_warp_boundaries() {
        let m = 50;
        let t = uniform_grid(m);
        let source = vec![0.3, 0.7];
        let target = vec![0.4, 0.8];
        let gamma = monotone_landmark_warp(&source, &target, &t);
        assert!(
            (gamma[0] - t[0]).abs() < 1e-15,
            "Warp must start at domain start"
        );
        assert!(
            (gamma[m - 1] - t[m - 1]).abs() < 1e-15,
            "Warp must end at domain end"
        );
    }

    #[test]
    fn test_detect_peaks_sin() {
        let m = 200;
        let t = uniform_grid(m);
        // sin(2πt) has peak at t≈0.25
        let curve = crate::test_helpers::sine_curve(&t);
        let lms = detect_landmarks(&curve, &t, LandmarkKind::Peak, 0.1);
        assert!(
            !lms.is_empty(),
            "Should detect at least one peak in sin(2πt)"
        );
        assert!(
            (lms[0].position - 0.25).abs() < 0.02,
            "Peak should be near 0.25, got {}",
            lms[0].position
        );
    }

    #[test]
    fn test_detect_valleys() {
        let m = 200;
        let t = uniform_grid(m);
        // sin(2πt) has valley at t≈0.75
        let curve = crate::test_helpers::sine_curve(&t);
        let lms = detect_landmarks(&curve, &t, LandmarkKind::Valley, 0.1);
        assert!(
            !lms.is_empty(),
            "Should detect at least one valley in sin(2πt)"
        );
        assert!(
            (lms[0].position - 0.75).abs() < 0.02,
            "Valley should be near 0.75, got {}",
            lms[0].position
        );
    }

    #[test]
    fn test_detect_zero_crossings() {
        let m = 200;
        let t = uniform_grid(m);
        // sin(2πt) crosses zero at t=0, 0.5, 1.0
        let curve = crate::test_helpers::sine_curve(&t);
        let lms = detect_landmarks(&curve, &t, LandmarkKind::ZeroCrossing, 0.0);
        assert!(!lms.is_empty(), "Should detect zero crossings in sin(2πt)");
        // The crossing near 0.5 should be found
        let has_half = lms.iter().any(|l| (l.position - 0.5).abs() < 0.02);
        assert!(has_half, "Should detect zero crossing near t=0.5");
    }

    #[test]
    fn test_registration_reduces_variability() {
        let m = 100;
        let n = 5;
        let t = uniform_grid(m);

        // Create phase-shifted sinusoids: sin(2π(t - shift))
        let shifts = [0.0, 0.02, -0.03, 0.04, -0.01];
        let mut col_major = vec![0.0; n * m];
        for i in 0..n {
            for j in 0..m {
                col_major[i + j * n] = (2.0 * PI * (t[j] - shifts[i])).sin();
            }
        }
        let data = FdMatrix::from_column_major(col_major, n, m).unwrap();

        let result = detect_and_register(&data, &t, LandmarkKind::Peak, 0.5, 1);

        // After registration, peak positions should be more aligned
        // Check by measuring variance of peak positions in registered curves
        let mut reg_peaks = Vec::new();
        for i in 0..n {
            let curve = result.registered.row(i);
            let lms = detect_landmarks(&curve, &t, LandmarkKind::Peak, 0.5);
            if let Some(p) = lms.first() {
                reg_peaks.push(p.position);
            }
        }

        if reg_peaks.len() >= 2 {
            let mean_pos: f64 = reg_peaks.iter().sum::<f64>() / reg_peaks.len() as f64;
            let variance: f64 = reg_peaks
                .iter()
                .map(|&p| (p - mean_pos).powi(2))
                .sum::<f64>()
                / reg_peaks.len() as f64;
            assert!(
                variance < 0.01,
                "After registration, peak position variance should be small, got {variance}"
            );
        }
    }

    #[test]
    fn test_single_curve_identity() {
        let m = 50;
        let t = uniform_grid(m);
        let curve = crate::test_helpers::sine_curve(&t);
        let data = FdMatrix::from_column_major(curve.clone(), 1, m).unwrap();
        let result = detect_and_register(&data, &t, LandmarkKind::Peak, 0.1, 1);
        // Single curve registration should be close to identity
        let max_diff: f64 = (0..m)
            .map(|j| (result.registered[(0, j)] - data[(0, j)]).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff < 0.1,
            "Single curve should be nearly unchanged, max_diff={max_diff}"
        );
    }

    #[test]
    fn test_no_landmarks_identity() {
        let m = 50;
        let t = uniform_grid(m);
        // Constant curve → no peaks
        let data = FdMatrix::from_column_major(vec![1.0; m], 1, m).unwrap();
        let landmarks = vec![vec![]];
        let result = landmark_register(&data, &t, &landmarks, None);
        // With no landmarks, warp should be identity
        for j in 0..m {
            assert!(
                (result.gammas[(0, j)] - t[j]).abs() < 1e-10,
                "No-landmark warp should be identity at j={j}"
            );
        }
    }

    // ── Reference-value tests (scipy PCHIP) ─────────────────────────────────

    #[test]
    fn test_monotone_warp_reference_scipy_pchip() {
        // Reference: scipy.interpolate.PchipInterpolator([0,0.4,0.7,1], [0,0.3,0.6,1])
        // evaluated at linspace(0,1,11)
        let eval_11: Vec<f64> = (0..11).map(|i| i as f64 / 10.0).collect();
        let warp = monotone_landmark_warp(&[0.3, 0.6], &[0.4, 0.7], &eval_11);

        #[rustfmt::skip]
        let scipy_ref = [
            0.000000000000000, 0.064845278864971, 0.137206457925636,
            0.215964408023483, 0.300000000000000, 0.390737116764514,
            0.490606653620352, 0.600000000000000, 0.721164021164021,
            0.855026455026455, 1.000000000000000,
        ];

        assert_eq!(warp.len(), 11);
        for (j, (&actual, &expected)) in warp.iter().zip(scipy_ref.iter()).enumerate() {
            assert!(
                (actual - expected).abs() < 0.01,
                "warp[{j}]: got {actual:.6}, expected {expected:.6}"
            );
        }
    }

    #[test]
    fn test_detect_landmarks_short_curve() {
        // m < 3 should return empty
        let t = vec![0.0, 1.0];
        let curve = vec![1.0, 2.0];
        assert!(detect_landmarks(&curve, &t, LandmarkKind::Peak, 0.0).is_empty());
    }

    #[test]
    fn test_detect_landmarks_mismatched_lengths() {
        let t = vec![0.0, 0.5, 1.0];
        let curve = vec![1.0, 2.0]; // wrong length
        assert!(detect_landmarks(&curve, &t, LandmarkKind::Peak, 0.0).is_empty());
    }

    #[test]
    fn test_detect_landmarks_custom_kind() {
        let t = uniform_grid(50);
        let curve = crate::test_helpers::sine_curve(&t);
        // Custom kind always returns empty
        assert!(detect_landmarks(&curve, &t, LandmarkKind::Custom, 0.0).is_empty());
    }

    #[test]
    fn test_detect_inflections() {
        let m = 200;
        let t = uniform_grid(m);
        // sin(2πt) has inflections at t≈0 and t≈0.5
        let curve = crate::test_helpers::sine_curve(&t);
        let lms = detect_landmarks(&curve, &t, LandmarkKind::Inflection, 0.0);
        assert!(!lms.is_empty(), "Should detect inflection points");
        // Check kind
        assert!(lms
            .iter()
            .all(|l| matches!(l.kind, LandmarkKind::Inflection)));
    }

    #[test]
    fn test_detect_inflections_short_curve() {
        // m < 4 should return empty
        let t = vec![0.0, 0.5, 1.0];
        let curve = vec![0.0, 1.0, 0.0];
        let lms = detect_landmarks(&curve, &t, LandmarkKind::Inflection, 0.0);
        assert!(lms.is_empty());
    }

    #[test]
    fn test_detect_peaks_high_prominence_filter() {
        let m = 200;
        let t = uniform_grid(m);
        // Small bumps should be filtered by high prominence
        let curve: Vec<f64> = t.iter().map(|&ti| 0.01 * (2.0 * PI * ti).sin()).collect();
        let lms = detect_landmarks(&curve, &t, LandmarkKind::Peak, 1.0);
        assert!(lms.is_empty(), "High prominence should filter small bumps");
    }

    #[test]
    fn test_detect_valleys_high_prominence_filter() {
        let m = 200;
        let t = uniform_grid(m);
        let curve: Vec<f64> = t.iter().map(|&ti| 0.01 * (2.0 * PI * ti).sin()).collect();
        let lms = detect_landmarks(&curve, &t, LandmarkKind::Valley, 1.0);
        assert!(
            lms.is_empty(),
            "High prominence should filter small valleys"
        );
    }

    #[test]
    fn test_hermite_tangents_two_points() {
        // k=2 branch
        let (delta, d) = hermite_tangents(&[0.0, 1.0], &[0.0, 1.0]);
        assert_eq!(delta.len(), 1);
        assert!((delta[0] - 1.0).abs() < 1e-15);
        assert!((d[0] - 1.0).abs() < 1e-15);
        assert!((d[1] - 1.0).abs() < 1e-15);
    }

    #[test]
    fn test_hermite_tangents_zero_dx() {
        // Two coincident knots → delta should be 0
        let (delta, _d) = hermite_tangents(&[0.5, 0.5, 1.0], &[1.0, 2.0, 3.0]);
        assert!((delta[0]).abs() < 1e-10, "Zero dx should give zero delta");
    }

    #[test]
    fn test_landmark_register_empty_data() {
        let data = FdMatrix::zeros(0, 0);
        let result = landmark_register(&data, &[], &[], None);
        assert_eq!(result.registered.nrows(), 0);
    }

    #[test]
    fn test_landmark_register_mismatched_argvals() {
        let m = 10;
        let _t = uniform_grid(m);
        let data = FdMatrix::from_column_major(vec![1.0; m], 1, m).unwrap();
        let wrong_t = vec![0.0; m + 1]; // wrong length
        let landmarks = vec![vec![0.5]];
        let result = landmark_register(&data, &wrong_t, &landmarks, None);
        // Should return early with cloned data
        assert_eq!(result.registered.nrows(), 1);
    }

    #[test]
    fn test_landmark_register_mismatched_n_landmarks() {
        let m = 10;
        let t = uniform_grid(m);
        let data = FdMatrix::from_column_major(vec![1.0; 2 * m], 2, m).unwrap();
        // Only provide 1 landmark vec for 2 curves
        let landmarks = vec![vec![0.5]];
        let result = landmark_register(&data, &t, &landmarks, None);
        assert_eq!(result.registered.nrows(), 2);
    }

    /// Every row of `gammas` must be a valid warp of the domain: endpoints pinned
    /// to the domain ends and non-decreasing (GH #78: inconsistent input used to
    /// return all-zero warps).
    fn assert_valid_identity_warps(gammas: &FdMatrix, t0: f64, t1: f64) {
        let (n, m) = gammas.shape();
        for i in 0..n {
            let g = gammas.row(i);
            assert!((g[0] - t0).abs() < 1e-12, "row {i}: gamma(start)={}", g[0]);
            assert!(
                (g[m - 1] - t1).abs() < 1e-12,
                "row {i}: gamma(end)={}",
                g[m - 1]
            );
            for j in 1..m {
                let expected = t0 + (t1 - t0) * j as f64 / (m - 1) as f64;
                assert!(
                    (g[j] - expected).abs() < 1e-12,
                    "row {i}: not identity at {j}"
                );
            }
        }
    }

    #[test]
    fn test_gh78_inconsistent_input_returns_identity_warps() {
        let m = 61;
        let t = uniform_grid(m);
        // 3 curves, 2 landmark rows (issue repro).
        let data = FdMatrix::from_column_major(vec![1.0; 3 * m], 3, m).unwrap();
        let landmarks = vec![vec![0.4], vec![0.5]];
        let r = landmark_register(&data, &t, &landmarks, None);
        assert_eq!(r.gammas.shape(), (3, m));
        assert_valid_identity_warps(&r.gammas, 0.0, 1.0);
        assert_eq!(r.registered, data);

        // argvals of the wrong length: identity on the stated domain [2, 5].
        let wrong_t: Vec<f64> = (0..=10).map(|k| 2.0 + 0.3 * k as f64).collect();
        let lms3 = vec![vec![3.0], vec![3.5], vec![4.0]];
        let r = landmark_register(&data, &wrong_t, &lms3, None);
        assert_valid_identity_warps(&r.gammas, 2.0, 5.0);

        // detect_and_register with mismatched argvals.
        let r = detect_and_register(&data, &wrong_t, LandmarkKind::Peak, 0.1, 1);
        assert_eq!(r.gammas.shape(), (3, m));
        assert_valid_identity_warps(&r.gammas, 2.0, 5.0);
    }

    #[test]
    fn test_landmark_register_with_target() {
        let m = 100;
        let n = 3;
        let t = uniform_grid(m);
        let mut col_major = vec![0.0; n * m];
        for i in 0..n {
            for j in 0..m {
                col_major[i + j * n] = (2.0 * PI * (t[j] - 0.02 * i as f64)).sin();
            }
        }
        let data = FdMatrix::from_column_major(col_major, n, m).unwrap();
        let landmarks = vec![vec![0.25], vec![0.27], vec![0.29]];
        let target = vec![0.25];
        let result = landmark_register(&data, &t, &landmarks, Some(&target));
        assert_eq!(result.target_landmarks, vec![0.25]);
        assert_eq!(result.registered.shape(), (n, m));
    }

    #[test]
    fn test_detect_and_register_empty() {
        let data = FdMatrix::zeros(0, 0);
        let result = detect_and_register(&data, &[], LandmarkKind::Peak, 0.1, 1);
        assert_eq!(result.registered.nrows(), 0);
        assert!(result.landmarks.is_empty());
    }

    #[test]
    fn test_detect_and_register_mismatched_argvals() {
        let m = 10;
        let data = FdMatrix::from_column_major(vec![1.0; m], 1, m).unwrap();
        let wrong_t = vec![0.0; m + 1];
        let result = detect_and_register(&data, &wrong_t, LandmarkKind::Peak, 0.1, 1);
        assert_eq!(result.registered.nrows(), 1);
    }

    #[test]
    fn test_monotone_warp_reference_scipy_extreme() {
        // Reference: scipy PchipInterpolator([0,0.5,0.6,1], [0,0.2,0.8,1])
        // Extreme warp: source landmarks [0.2, 0.8] mapped to [0.5, 0.6]
        let eval_11: Vec<f64> = (0..11).map(|i| i as f64 / 10.0).collect();
        let warp = monotone_landmark_warp(&[0.2, 0.8], &[0.5, 0.6], &eval_11);

        #[rustfmt::skip]
        let scipy_ref = [
            0.000000000000000, 0.005903448275862, 0.025710344827586,
            0.062565517241379, 0.119613793103448, 0.200000000000000,
            0.800000000000000, 0.893750000000000, 0.955555555555556,
            0.989583333333333, 1.000000000000000,
        ];

        assert_eq!(warp.len(), 11);
        for (j, (&actual, &expected)) in warp.iter().zip(scipy_ref.iter()).enumerate() {
            assert!(
                (actual - expected).abs() < 0.02,
                "warp[{j}]: got {actual:.6}, expected {expected:.6}"
            );
        }

        // Verify monotonicity
        for j in 1..warp.len() {
            assert!(
                warp[j] >= warp[j - 1],
                "Monotonicity violated at {j}: {} < {}",
                warp[j],
                warp[j - 1]
            );
        }
    }

    // ── try_landmark_register / try_detect_and_register (GH #90) ──

    fn bumps(centers: &[f64], m: usize) -> (FdMatrix, Vec<f64>) {
        let t = uniform_grid(m);
        let mut data = FdMatrix::zeros(centers.len(), m);
        for (i, &c) in centers.iter().enumerate() {
            for j in 0..m {
                data[(i, j)] = (-((t[j] - c) / 0.08).powi(2)).exp() + 0.3 * (2.0 * PI * t[j]).sin();
            }
        }
        (data, t)
    }

    fn assert_bit_identical(a: &LandmarkResult, b: &LandmarkResult) {
        let bits = |x: &[f64]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(a.registered.shape(), b.registered.shape());
        assert_eq!(bits(a.registered.as_slice()), bits(b.registered.as_slice()));
        assert_eq!(bits(a.gammas.as_slice()), bits(b.gammas.as_slice()));
        assert_eq!(bits(&a.target_landmarks), bits(&b.target_landmarks));
        assert_eq!(a.landmarks, b.landmarks);
    }

    fn err_param(e: FdarError) -> (&'static str, bool) {
        match e {
            FdarError::InvalidDimension { parameter, .. } => (parameter, true),
            FdarError::InvalidParameter { parameter, .. } => (parameter, false),
            other => panic!("unexpected error variant: {other:?}"),
        }
    }

    #[test]
    fn test_try_landmark_register_bit_identical_on_valid_input() {
        let (data, t) = bumps(&[0.35, 0.45, 0.55, 0.62], 81);
        let cases: Vec<(Vec<Vec<f64>>, Option<Vec<f64>>)> = vec![
            (vec![vec![0.35], vec![0.45], vec![0.55], vec![0.62]], None),
            (
                vec![vec![0.35], vec![0.45], vec![0.55], vec![0.62]],
                Some(vec![0.5]),
            ),
            (
                vec![
                    vec![0.2, 0.35],
                    vec![0.25, 0.45],
                    vec![0.3, 0.55],
                    vec![0.1, 0.62],
                ],
                None,
            ),
            (
                vec![
                    vec![0.2, 0.35],
                    vec![0.25, 0.45],
                    vec![0.3, 0.55],
                    vec![0.1, 0.62],
                ],
                Some(vec![0.0, 1.0]), // endpoints are inside the closed domain
            ),
            (vec![vec![]; 4], None), // K = 0 -> identity warps
        ];
        for (lms, target) in &cases {
            let legacy = landmark_register(&data, &t, lms, target.as_deref());
            let fallible = try_landmark_register(&data, &t, lms, target.as_deref()).unwrap();
            assert_bit_identical(&legacy, &fallible);
        }
        // Non-uniform grid as well.
        let tn: Vec<f64> = t.iter().map(|&x| x * x).collect();
        let lms = vec![vec![0.2], vec![0.3], vec![0.4], vec![0.5]];
        let legacy = landmark_register(&data, &tn, &lms, None);
        let fallible = try_landmark_register(&data, &tn, &lms, None).unwrap();
        assert_bit_identical(&legacy, &fallible);
    }

    #[test]
    fn test_try_landmark_register_valid_input_hits_target() {
        // Independent check: gamma(target) == source landmark for each curve.
        let m = 101;
        let (data, t) = bumps(&[0.4, 0.6], m);
        let res = try_landmark_register(&data, &t, &[vec![0.4], vec![0.6]], Some(&[0.5])).unwrap();
        let j = 50; // t[50] = 0.5
        assert!((res.gammas[(0, j)] - 0.4).abs() < 1e-12);
        assert!((res.gammas[(1, j)] - 0.6).abs() < 1e-12);
    }

    #[test]
    fn test_try_landmark_register_dimension_errors() {
        let (data, t) = bumps(&[0.4, 0.6], 31);
        let lms = vec![vec![0.4], vec![0.6]];

        let empty = FdMatrix::zeros(0, 31);
        let e = try_landmark_register(&empty, &t, &[], None).unwrap_err();
        assert_eq!(err_param(e), ("data", true));
        let empty_m = FdMatrix::zeros(2, 0);
        let e = try_landmark_register(&empty_m, &[], &lms, None).unwrap_err();
        assert_eq!(err_param(e), ("data", true));

        let e = try_landmark_register(&data, &t[..30], &lms, None).unwrap_err();
        assert_eq!(err_param(e), ("argvals", true));

        let e = try_landmark_register(&data, &t, &lms[..1], None).unwrap_err();
        assert_eq!(err_param(e), ("landmarks", true));

        let ragged = vec![vec![0.4], vec![0.3, 0.6]];
        let e = try_landmark_register(&data, &t, &ragged, None).unwrap_err();
        assert_eq!(err_param(e), ("landmarks", true));
        assert!(format!(
            "{}",
            try_landmark_register(&data, &t, &ragged, None).unwrap_err()
        )
        .contains("curve 1"));

        let e = try_landmark_register(&data, &t, &lms, Some(&[0.3, 0.5])).unwrap_err();
        assert_eq!(err_param(e), ("target", true));
    }

    #[test]
    fn test_try_landmark_register_parameter_errors() {
        let (data, t) = bumps(&[0.4, 0.6], 31);
        let ok = vec![vec![0.4], vec![0.6]];

        // argvals: non-finite, non-increasing
        let mut t_nan = t.clone();
        t_nan[5] = f64::NAN;
        assert_eq!(
            err_param(try_landmark_register(&data, &t_nan, &ok, None).unwrap_err()),
            ("argvals", false)
        );
        let mut t_dup = t.clone();
        t_dup[6] = t_dup[5];
        assert_eq!(
            err_param(try_landmark_register(&data, &t_dup, &ok, None).unwrap_err()),
            ("argvals", false)
        );

        // landmarks: non-finite, out of domain (both sides), non-increasing
        for bad in [
            vec![vec![0.4], vec![f64::INFINITY]],
            vec![vec![0.4], vec![f64::NAN]],
            vec![vec![-0.1], vec![0.6]],
            vec![vec![0.4], vec![1.0 + 1e-9]],
        ] {
            assert_eq!(
                err_param(try_landmark_register(&data, &t, &bad, None).unwrap_err()),
                ("landmarks", false),
                "{bad:?}"
            );
        }
        let unsorted = vec![vec![0.5, 0.3], vec![0.3, 0.6]];
        assert_eq!(
            err_param(try_landmark_register(&data, &t, &unsorted, None).unwrap_err()),
            ("landmarks", false)
        );
        let tied = vec![vec![0.3, 0.6], vec![0.6, 0.6]];
        assert_eq!(
            err_param(try_landmark_register(&data, &t, &tied, None).unwrap_err()),
            ("landmarks", false)
        );

        // target: non-finite, out of domain, non-increasing
        let ok2 = vec![vec![0.3, 0.6], vec![0.35, 0.7]];
        for bad in [[0.3, f64::NAN], [0.3, 1.5], [-0.5, 0.5], [0.6, 0.4]] {
            assert_eq!(
                err_param(try_landmark_register(&data, &t, &ok2, Some(&bad)).unwrap_err()),
                ("target", false),
                "{bad:?}"
            );
        }
    }

    #[test]
    fn test_try_detect_and_register_bit_identical_and_errors() {
        let (data, t) = bumps(&[0.35, 0.45, 0.55], 101);
        for kind in [
            LandmarkKind::Peak,
            LandmarkKind::Valley,
            LandmarkKind::ZeroCrossing,
        ] {
            for count in [1, 2] {
                let legacy = detect_and_register(&data, &t, kind, 0.1, count);
                let fallible = try_detect_and_register(&data, &t, kind, 0.1, count).unwrap();
                assert_bit_identical(&legacy, &fallible);
            }
        }
        let empty = FdMatrix::zeros(0, 101);
        assert_eq!(
            err_param(try_detect_and_register(&empty, &t, LandmarkKind::Peak, 0.1, 1).unwrap_err()),
            ("data", true)
        );
        assert_eq!(
            err_param(
                try_detect_and_register(&data, &t[1..], LandmarkKind::Peak, 0.1, 1).unwrap_err()
            ),
            ("argvals", true)
        );
        let rev: Vec<f64> = t.iter().rev().copied().collect();
        assert_eq!(
            err_param(
                try_detect_and_register(&data, &rev, LandmarkKind::Peak, 0.1, 1).unwrap_err()
            ),
            ("argvals", false)
        );
        assert_eq!(
            err_param(
                try_detect_and_register(&data, &t, LandmarkKind::Peak, f64::NAN, 1).unwrap_err()
            ),
            ("min_prominence", false)
        );
    }
}
