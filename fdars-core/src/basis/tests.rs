//! Tests for basis functions.

use super::*;
use crate::matrix::FdMatrix;
use crate::test_helpers::uniform_grid;
use nalgebra::DVector;
use std::f64::consts::PI;

/// Generate sine wave data
fn sine_wave(t: &[f64], freq: f64) -> Vec<f64> {
    t.iter().map(|&ti| (2.0 * PI * freq * ti).sin()).collect()
}

// ============== B-spline basis tests ==============

#[test]
fn test_bspline_basis_dimensions() {
    let t = uniform_grid(50);
    let nknots = 10;
    let order = 4;
    let basis = bspline_basis(&t, nknots, order);

    let expected_nbasis = nknots + order;
    assert_eq!(basis.len(), t.len() * expected_nbasis);
}

#[test]
fn test_bspline_basis_partition_of_unity() {
    // B-splines should sum to 1 at each point (partition of unity)
    let t = uniform_grid(50);
    let nknots = 8;
    let order = 4;
    let basis = bspline_basis(&t, nknots, order);

    let nbasis = nknots + order;
    for i in 0..t.len() {
        let sum: f64 = (0..nbasis).map(|j| basis[i + j * t.len()]).sum();
        assert!(
            (sum - 1.0).abs() < 1e-10,
            "B-spline partition of unity failed at point {}: sum = {}",
            i,
            sum
        );
    }
}

#[test]
fn test_bspline_basis_non_negative() {
    let t = uniform_grid(50);
    let basis = bspline_basis(&t, 8, 4);

    for &val in &basis {
        assert!(val >= -1e-10, "B-spline values should be non-negative");
    }
}

#[test]
fn test_bspline_basis_boundary() {
    // Test that basis functions work at boundary points
    let t = vec![0.0, 0.5, 1.0];
    let basis = bspline_basis(&t, 5, 4);

    // Should have valid output (no NaN or Inf)
    for &val in &basis {
        assert!(val.is_finite(), "B-spline should produce finite values");
    }
}

// ============== Fourier basis tests ==============

#[test]
fn test_fourier_basis_dimensions() {
    let t = uniform_grid(50);
    let nbasis = 7;
    let basis = fourier_basis(&t, nbasis);

    assert_eq!(basis.len(), t.len() * nbasis);
}

#[test]
fn test_fourier_basis_constant_first_column() {
    let t = uniform_grid(50);
    let nbasis = 7;
    let basis = fourier_basis(&t, nbasis);

    // First column should be constant (DC component = 1)
    let first_val = basis[0];
    for i in 0..t.len() {
        assert!(
            (basis[i] - first_val).abs() < 1e-10,
            "First Fourier column should be constant"
        );
    }
}

#[test]
fn test_fourier_basis_sin_cos_range() {
    let t = uniform_grid(100);
    let nbasis = 11;
    let basis = fourier_basis(&t, nbasis);

    // Sin and cos values should be in [-1, 1]
    for &val in &basis {
        assert!((-1.0 - 1e-10..=1.0 + 1e-10).contains(&val));
    }
}

#[test]
fn test_fourier_basis_with_period() {
    let t = uniform_grid(100);
    let nbasis = 5;
    let period = 0.5;
    let basis = fourier_basis_with_period(&t, nbasis, period);

    assert_eq!(basis.len(), t.len() * nbasis);
    // Verify first column is constant
    let first_val = basis[0];
    for i in 0..t.len() {
        assert!((basis[i] - first_val).abs() < 1e-10);
    }
}

#[test]
fn test_fourier_basis_period_affects_frequency() {
    let t = uniform_grid(100);
    let nbasis = 5;

    let basis1 = fourier_basis_with_period(&t, nbasis, 1.0);
    let basis2 = fourier_basis_with_period(&t, nbasis, 0.5);

    // Different periods should give different basis matrices
    let n = t.len();
    let mut any_different = false;
    for i in 0..n {
        // Compare second column (first sin term)
        if (basis1[i + n] - basis2[i + n]).abs() > 1e-10 {
            any_different = true;
            break;
        }
    }
    assert!(
        any_different,
        "Different periods should produce different bases"
    );
}

// ============== Difference matrix tests ==============

#[test]
fn test_difference_matrix_order_zero() {
    let d = difference_matrix(5, 0);
    assert_eq!(d.nrows(), 5);
    assert_eq!(d.ncols(), 5);

    // Should be identity matrix
    for i in 0..5 {
        for j in 0..5 {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((d[(i, j)] - expected).abs() < 1e-10);
        }
    }
}

#[test]
fn test_difference_matrix_first_order() {
    let d = difference_matrix(5, 1);
    assert_eq!(d.nrows(), 4);
    assert_eq!(d.ncols(), 5);

    // First order differences: D * [1,2,3,4,5] = [1,1,1,1]
    let x = DVector::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    let dx = &d * x;
    for i in 0..4 {
        assert!((dx[i] - 1.0).abs() < 1e-10);
    }
}

#[test]
fn test_difference_matrix_second_order() {
    let d = difference_matrix(5, 2);
    assert_eq!(d.nrows(), 3);
    assert_eq!(d.ncols(), 5);

    // Second order differences of linear: D^2 * [1,2,3,4,5] = [0,0,0]
    let x = DVector::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    let dx = &d * x;
    for i in 0..3 {
        assert!(dx[i].abs() < 1e-10, "Second diff of linear should be zero");
    }
}

#[test]
fn test_difference_matrix_quadratic() {
    let d = difference_matrix(5, 2);

    // Second order differences of quadratic: D^2 * [1,4,9,16,25] = [2,2,2]
    let x = DVector::from_vec(vec![1.0, 4.0, 9.0, 16.0, 25.0]);
    let dx = &d * x;
    for i in 0..3 {
        assert!(
            (dx[i] - 2.0).abs() < 1e-10,
            "Second diff of squares should be 2"
        );
    }
}

// ============== Basis projection tests ==============

/// Create an FdMatrix from per-curve data (each curve is one row).
/// The input flat data is in "row of rows" order: all values for curve 0, then curve 1, etc.
/// We need to convert to column-major layout.
fn make_matrix(flat_row_major: &[f64], n: usize, m: usize) -> FdMatrix {
    let mut col_major = vec![0.0; n * m];
    for i in 0..n {
        for j in 0..m {
            col_major[i + j * n] = flat_row_major[i * m + j];
        }
    }
    FdMatrix::from_column_major(col_major, n, m).unwrap()
}

#[test]
fn test_fdata_to_basis_1d_bspline() {
    let t = uniform_grid(50);
    let n = 5;
    let m = t.len();

    // Create simple data (n curves, each shifted linear)
    let flat: Vec<f64> = (0..n)
        .flat_map(|i| t.iter().map(move |&ti| ti + i as f64 * 0.1))
        .collect();
    let data = make_matrix(&flat, n, m);

    let result = fdata_to_basis_1d(&data, &t, 10, 0);
    assert!(result.is_some());

    let res = result.unwrap();
    assert!(res.n_basis > 0);
    assert_eq!(res.coefficients.nrows(), n);
    assert_eq!(res.coefficients.ncols(), res.n_basis);
}

#[test]
fn test_fdata_to_basis_1d_fourier() {
    let t = uniform_grid(50);
    let n = 5;
    let m = t.len();

    // Create sine wave data
    let flat: Vec<f64> = (0..n).flat_map(|_| sine_wave(&t, 2.0)).collect();
    let data = make_matrix(&flat, n, m);

    let result = fdata_to_basis_1d(&data, &t, 7, 1);
    assert!(result.is_some());

    let res = result.unwrap();
    assert_eq!(res.n_basis, 7);
}

#[test]
fn test_fdata_to_basis_1d_invalid_input() {
    let t = uniform_grid(50);

    // Empty data
    let empty = FdMatrix::zeros(0, 50);
    let result = fdata_to_basis_1d(&empty, &t, 10, 0);
    assert!(result.is_none());

    // nbasis too small
    let data = FdMatrix::zeros(1, 50);
    let result = fdata_to_basis_1d(&data, &t, 1, 0);
    assert!(result.is_none());
}

#[test]
fn test_basis_roundtrip() {
    let t = uniform_grid(100);
    let n = 1;
    let m = t.len();

    // Create smooth sine wave data (Fourier basis should represent exactly)
    let raw = sine_wave(&t, 1.0);
    let data = FdMatrix::from_column_major(raw.clone(), n, m).unwrap();

    // Project to Fourier basis with enough terms
    let proj = fdata_to_basis_1d(&data, &t, 5, 1).unwrap();

    // Reconstruct
    let reconstructed = basis_to_fdata_1d(&proj.coefficients, &t, proj.n_basis, 1);

    // Should approximately match original for a simple sine wave
    let mut max_error = 0.0;
    for j in 0..m {
        let err = (raw[j] - reconstructed[(0, j)]).abs();
        if err > max_error {
            max_error = err;
        }
    }
    assert!(max_error < 0.5, "Roundtrip error too large: {}", max_error);
}

/// Regression for GH #33: `fdata_to_basis` / `basis_to_fdata` transposed the
/// result for `n > 1` curves (a curve-major buffer was fed to a column-major
/// constructor), so multi-curve round-trips were worse than a constant fit,
/// did not improve with `n_basis`, and left the data range. `n = 1` masked it.
#[test]
fn test_bspline_roundtrip_multi_curve_is_least_squares() {
    let m = 80;
    let n = 6;
    let t = uniform_grid(m);
    let mut data = FdMatrix::zeros(n, m);
    for i in 0..n {
        let phase = 0.4 * i as f64;
        let slope = 0.3 * i as f64;
        for j in 0..m {
            data[(i, j)] = (2.0 * PI * t[j] + phase).sin() + slope * t[j];
        }
    }

    // Per-curve constant fit — any least-squares basis fit must beat this.
    let mut const_ss = 0.0;
    let (mut dmin, mut dmax) = (f64::INFINITY, f64::NEG_INFINITY);
    for i in 0..n {
        let mean = (0..m).map(|j| data[(i, j)]).sum::<f64>() / m as f64;
        for j in 0..m {
            const_ss += (data[(i, j)] - mean).powi(2);
            dmin = dmin.min(data[(i, j)]);
            dmax = dmax.max(data[(i, j)]);
        }
    }
    let const_rms = (const_ss / (n * m) as f64).sqrt();

    let rms_at = |nb: usize| -> f64 {
        let proj = fdata_to_basis_1d(&data, &t, nb, 0).unwrap();
        let recon = basis_to_fdata_1d(&proj.coefficients, &t, proj.n_basis, 0);
        let mut ss = 0.0;
        for i in 0..n {
            for j in 0..m {
                let v = recon[(i, j)];
                assert!(
                    v > dmin - 1.0 && v < dmax + 1.0,
                    "nb={nb}: reconstruction {v:.2} left data range [{dmin:.2}, {dmax:.2}]"
                );
                ss += (data[(i, j)] - v).powi(2);
            }
        }
        (ss / (n * m) as f64).sqrt()
    };

    let rms_lo = rms_at(8);
    let rms_hi = rms_at(25);
    assert!(
        rms_lo < const_rms,
        "nb=8 LS residual {rms_lo:.4} must beat constant fit {const_rms:.4}"
    );
    assert!(
        rms_hi < rms_lo,
        "more basis functions must fit better: nb=25 {rms_hi:.4} !< nb=8 {rms_lo:.4}"
    );
}

#[test]
fn test_basis_to_fdata_empty_input() {
    let empty = FdMatrix::zeros(0, 0);
    let result = basis_to_fdata_1d(&empty, &[], 5, 0);
    assert!(result.is_empty());
}

// ============== P-spline fitting tests ==============

#[test]
fn test_pspline_fit_1d_basic() {
    let t = uniform_grid(50);
    let n = 3;
    let m = t.len();

    // Create noisy data
    let flat: Vec<f64> = (0..n)
        .flat_map(|i| {
            t.iter()
                .enumerate()
                .map(move |(j, &ti)| (2.0 * PI * ti).sin() + 0.1 * (i * j) as f64 % 1.0)
        })
        .collect();
    let data = make_matrix(&flat, n, m);

    let result = pspline_fit(&data, &t, 15, 1.0, 2);
    assert!(result.is_some());

    let res = result.unwrap();
    assert!(res.n_basis > 0);
    assert_eq!(res.fitted.nrows(), n);
    assert_eq!(res.fitted.ncols(), m);
    assert!(res.rss >= 0.0);
    assert!(res.edf > 0.0);
    assert!(res.gcv.is_finite());
}

#[test]
fn test_pspline_fit_1d_smoothness() {
    let t = uniform_grid(50);
    let n = 1;
    let m = t.len();

    // Create noisy sine wave
    let raw: Vec<f64> = t
        .iter()
        .enumerate()
        .map(|(i, &ti)| (2.0 * PI * ti).sin() + 0.3 * ((i * 17) % 100) as f64 / 100.0)
        .collect();
    let data = FdMatrix::from_column_major(raw, n, m).unwrap();

    let low_lambda = pspline_fit(&data, &t, 15, 0.01, 2).unwrap();
    let high_lambda = pspline_fit(&data, &t, 15, 100.0, 2).unwrap();

    // Higher lambda should give lower edf (more smoothing)
    assert!(high_lambda.edf < low_lambda.edf);
}

#[test]
fn test_pspline_fit_1d_invalid_input() {
    let t = uniform_grid(50);
    let empty = FdMatrix::zeros(0, 50);
    let result = pspline_fit(&empty, &t, 15, 1.0, 2);
    assert!(result.is_none());
}

// ============== Fourier fitting tests ==============

#[test]
fn test_fourier_fit_1d_sine_wave() {
    let t = uniform_grid(100);
    let n = 1;
    let m = t.len();

    // Create pure sine wave
    let raw = sine_wave(&t, 2.0);
    let data = FdMatrix::from_column_major(raw, n, m).unwrap();

    let result = fourier_fit(&data, &t, 11);
    assert!(result.is_ok());

    let res = result.unwrap();
    assert!(res.rss < 1e-6, "Pure sine should have near-zero RSS");
}

#[test]
fn test_fourier_fit_1d_makes_nbasis_odd() {
    let t = uniform_grid(50);
    let raw = sine_wave(&t, 1.0);
    let data = FdMatrix::from_column_major(raw, 1, t.len()).unwrap();

    // Pass even nbasis
    let result = fourier_fit(&data, &t, 6);
    assert!(result.is_ok());

    // Should have been adjusted to odd
    let res = result.unwrap();
    assert!(res.n_basis % 2 == 1);
}

#[test]
fn test_fourier_fit_1d_criteria() {
    let t = uniform_grid(50);
    let raw = sine_wave(&t, 2.0);
    let data = FdMatrix::from_column_major(raw, 1, t.len()).unwrap();

    let result = fourier_fit(&data, &t, 9).unwrap();

    // All criteria should be finite
    assert!(result.gcv.is_finite());
    assert!(result.aic.is_finite());
    assert!(result.bic.is_finite());
}

#[test]
fn test_fourier_fit_1d_invalid_nbasis() {
    let t = uniform_grid(50);
    let raw = sine_wave(&t, 1.0);
    let data = FdMatrix::from_column_major(raw, 1, t.len()).unwrap();

    // nbasis < 3 should return None
    let result = fourier_fit(&data, &t, 2);
    assert!(result.is_err());
}

// ============== GCV selection tests ==============

#[test]
fn test_select_fourier_nbasis_gcv_range() {
    let t = uniform_grid(100);
    let raw = sine_wave(&t, 3.0);
    let data = FdMatrix::from_column_major(raw, 1, t.len()).unwrap();

    let best = select_fourier_nbasis_gcv(&data, &t, 3, 15);

    assert!((3..=15).contains(&best));
    assert!(best % 2 == 1, "Selected nbasis should be odd");
}

#[test]
fn test_select_fourier_nbasis_gcv_respects_min() {
    let t = uniform_grid(50);
    let raw = sine_wave(&t, 1.0);
    let data = FdMatrix::from_column_major(raw, 1, t.len()).unwrap();

    let best = select_fourier_nbasis_gcv(&data, &t, 7, 15);
    assert!(best >= 7);
}

// ============== Auto selection tests ==============

#[test]
fn test_select_basis_auto_1d_returns_results() {
    let t = uniform_grid(50);
    let n = 3;
    let m = t.len();

    let flat: Vec<f64> = (0..n).flat_map(|i| sine_wave(&t, 1.0 + i as f64)).collect();
    let data = make_matrix(&flat, n, m);

    let result = select_basis_auto(&data, &t, 0, 5, 15, 1.0, false);

    assert_eq!(result.selections.len(), n);
    for sel in &result.selections {
        assert!(sel.nbasis >= 3);
        assert!(!sel.coefficients.is_empty());
        assert_eq!(sel.fitted.len(), m);
    }
}

#[test]
fn test_select_basis_auto_1d_seasonal_hint() {
    let t = uniform_grid(100);
    let n = 1;
    let m = t.len();

    // Strong seasonal pattern
    let raw = sine_wave(&t, 5.0);
    let data = FdMatrix::from_column_major(raw, n, m).unwrap();

    let result = select_basis_auto(&data, &t, 0, 0, 0, -1.0, true);

    assert_eq!(result.selections.len(), 1);
    assert!(result.selections[0].seasonal_detected);
}

#[test]
fn test_select_basis_auto_1d_non_seasonal() {
    let t = uniform_grid(50);
    let n = 1;
    let m = t.len();

    // Constant data (definitely not seasonal)
    let raw: Vec<f64> = vec![1.0; m];
    let data = FdMatrix::from_column_major(raw, n, m).unwrap();

    let result = select_basis_auto(&data, &t, 0, 0, 0, -1.0, true);

    // Constant data shouldn't be detected as seasonal
    assert!(!result.selections[0].seasonal_detected);
}

#[test]
fn test_select_basis_auto_1d_criterion_options() {
    let t = uniform_grid(50);
    let raw = sine_wave(&t, 2.0);
    let data = FdMatrix::from_column_major(raw, 1, t.len()).unwrap();

    // Test all three criteria
    let gcv_result = select_basis_auto(&data, &t, 0, 0, 0, 1.0, false);
    let aic_result = select_basis_auto(&data, &t, 1, 0, 0, 1.0, false);
    let bic_result = select_basis_auto(&data, &t, 2, 0, 0, 1.0, false);

    assert_eq!(gcv_result.criterion, 0);
    assert_eq!(aic_result.criterion, 1);
    assert_eq!(bic_result.criterion, 2);
}

#[test]
fn test_nan_pspline_no_panic() {
    let t = uniform_grid(50);
    let mut y = sine_wave(&t, 2.0);
    y[10] = f64::NAN;
    let data = FdMatrix::from_column_major(y, 1, t.len()).unwrap();
    let result = pspline_fit(&data, &t, 10, 1.0, 2);
    // Should not panic; result may contain NaN
    assert!(result.is_some() || result.is_none());
}

#[test]
fn test_n1_fit() {
    // Single observation
    let t = uniform_grid(50);
    let y = sine_wave(&t, 1.0);
    let data = FdMatrix::from_column_major(y, 1, t.len()).unwrap();
    let result = fdata_to_basis_1d(&data, &t, 7, 1);
    assert!(result.is_some());
    let res = result.unwrap();
    assert_eq!(res.coefficients.nrows(), 1);
}

#[test]
fn test_single_point_basis() {
    // Single evaluation point: period = 0 so sin/cos terms produce NaN,
    // but the constant basis function (index 0) should be 1.0.
    let t = vec![0.5];
    let basis = fourier_basis(&t, 3);
    // fourier_basis returns column-major Vec<f64> of size n_points x nbasis
    assert_eq!(basis.len(), 3);
    assert!(
        (basis[0] - 1.0).abs() < 1e-12,
        "constant basis should be 1.0"
    );
}

// ============== B-spline generic (Scalar) tests — DOP-01 ==============

/// f64 known-properties for bspline_basis_from_knots::<f64> using INDEPENDENT
/// oracles (not a self-comparison): partition-of-unity and reflection symmetry.
/// A recurrence-body regression breaks one of these; the bit-parity guarantee at
/// T=f64 rests on `f64::from_f64` being the identity (covered by the FD tests).
#[test]
fn test_bspline_basis_from_knots_f64_known_properties() {
    use super::bspline::{bspline_basis_from_knots, construct_bspline_knots};
    // Symmetric setup: uniform knots on [0,1] and evaluation points symmetric about 0.5.
    let t: Vec<f64> = (0..8).map(|i| i as f64 / 7.0).collect();
    let n = t.len();
    let nknots = 5;
    let order = 4;
    let knots = construct_bspline_knots(0.0, 1.0, nknots, order);
    let nbasis = knots.len() - order;
    let basis: Vec<f64> = bspline_basis_from_knots::<f64>(&t, &knots, order);

    // Partition of unity: each row sums to exactly 1 (independent structural oracle).
    for i in 0..n {
        let sum: f64 = (0..nbasis).map(|j| basis[i + j * n]).sum();
        assert!(
            (sum - 1.0).abs() < 1e-12,
            "row {i} partition-of-unity sum={sum}"
        );
    }
    // Reflection symmetry: symmetric knots + symmetric grid ⇒ B(t_i, j) == B(t_{n-1-i}, nbasis-1-j).
    for i in 0..n {
        for j in 0..nbasis {
            let a = basis[i + j * n];
            let b = basis[(n - 1 - i) + (nbasis - 1 - j) * n];
            assert!(
                (a - b).abs() < 1e-12,
                "reflection symmetry break at ({i},{j}): {a} vs {b}"
            );
        }
    }
}

/// Forward-mode gradient check: tangent from bspline_basis_from_knots<Dual> + inner_product<Dual>
/// matches central finite difference within 1e-6 for each evaluation point t[i].
///
/// Combined objective: bspline_basis_from_knots(t, knots, order) → extract basis column j
/// → inner_product(col, curve_lifted, argvals) → scalar.
/// Differentiate w.r.t. each t[i] in turn via Dual::seed.
#[test]
fn test_bspline_inner_product_objective_dual() {
    use super::bspline::{bspline_basis_from_knots, construct_bspline_knots};
    use crate::autodiff::Dual;

    let t_f64: Vec<f64> = (0..8).map(|i| i as f64 / 7.0).collect();
    let n = t_f64.len();
    let nknots = 5;
    let order = 4;
    let knots = construct_bspline_knots(0.0, 1.0, nknots, order);
    let nbasis = knots.len() - order;
    // Choose a middle basis column (non-zero for interior t points)
    let col_j = nbasis / 2;
    // Fixed curve and argvals for the inner product (length = n, uniform)
    let argvals: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
    let curve: Vec<f64> = (0..n).map(|i| 0.3 + 0.1 * i as f64).collect();

    // Combined f64 objective for FD reference
    let obj_f64 = |t: &[f64]| -> f64 {
        let basis = bspline_basis_from_knots(t, &knots, order);
        let col: Vec<f64> = (0..n).map(|ti| basis[ti + col_j * n]).collect();
        crate::utility::inner_product(&col, &curve, &argvals)
    };

    let h = 1e-6_f64;

    for seed_idx in 0..n {
        // Build Dual input: seed t[seed_idx], rest are constants
        let t_dual: Vec<Dual> = t_f64
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                if i == seed_idx {
                    Dual::seed(v)
                } else {
                    Dual::constant(v)
                }
            })
            .collect();

        let basis_dual = bspline_basis_from_knots(&t_dual, &knots, order);
        let col_dual: Vec<Dual> = (0..n).map(|ti| basis_dual[ti + col_j * n]).collect();
        let curve_lifted: Vec<Dual> = curve.iter().map(|&v| Dual::constant(v)).collect();
        let result = crate::utility::inner_product(&col_dual, &curve_lifted, &argvals);
        let (_, tangent) = result.extract();

        // Central finite difference
        let mut t_plus = t_f64.clone();
        let mut t_minus = t_f64.clone();
        t_plus[seed_idx] += h;
        t_minus[seed_idx] -= h;
        let fd = (obj_f64(&t_plus) - obj_f64(&t_minus)) / (2.0 * h);

        let tol = 1e-6 * (1.0 + fd.abs());
        assert!(
            (tangent - fd).abs() <= tol,
            "Dual: t[{seed_idx}] tangent={tangent} vs FD={fd}, diff={}, tol={tol}",
            (tangent - fd).abs()
        );
    }
}

/// Reverse-mode gradient check: vjp gradient on all t coordinates from the combined
/// bspline + inner_product objective matches central FD within 1e-6 for each coordinate.
#[test]
fn test_bspline_inner_product_objective_var() {
    use super::bspline::{bspline_basis_from_knots, construct_bspline_knots};
    use crate::autodiff::{vjp, Scalar, Var};

    let t_f64: Vec<f64> = (0..8).map(|i| i as f64 / 7.0).collect();
    let n = t_f64.len();
    let nknots = 5;
    let order = 4;
    let knots = construct_bspline_knots(0.0, 1.0, nknots, order);
    let nbasis = knots.len() - order;
    let col_j = nbasis / 2;
    let argvals: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
    let curve: Vec<f64> = (0..n).map(|i| 0.3 + 0.1 * i as f64).collect();

    // Combined f64 objective for FD reference
    let obj_f64 = |t: &[f64]| -> f64 {
        let basis = bspline_basis_from_knots(t, &knots, order);
        let col: Vec<f64> = (0..n).map(|ti| basis[ti + col_j * n]).collect();
        crate::utility::inner_product(&col, &curve, &argvals)
    };

    // Lift curve and argvals as f64 captures; knots borrow f64 slices directly
    let knots_clone = knots.clone();
    let argvals_clone = argvals.clone();
    let curve_clone = curve.clone();
    let (_, grad) = vjp(
        |t: &[Var]| {
            let basis = bspline_basis_from_knots(t, &knots_clone, order);
            let col: Vec<Var> = (0..n).map(|ti| basis[ti + col_j * n]).collect();
            let curve_lifted: Vec<Var> = curve_clone
                .iter()
                .map(|&v| <Var as Scalar>::from_f64(v))
                .collect();
            crate::utility::inner_product(&col, &curve_lifted, &argvals_clone)
        },
        &t_f64,
    );

    let h = 1e-6_f64;
    for idx in 0..n {
        let mut t_plus = t_f64.clone();
        let mut t_minus = t_f64.clone();
        t_plus[idx] += h;
        t_minus[idx] -= h;
        let fd = (obj_f64(&t_plus) - obj_f64(&t_minus)) / (2.0 * h);

        let tol = 1e-6 * (1.0 + fd.abs());
        assert!(
            (grad[idx] - fd).abs() <= tol,
            "Var: grad[{idx}]={} vs FD={fd}, diff={}, tol={tol}",
            grad[idx],
            (grad[idx] - fd).abs()
        );
    }
}

/// Known-answer test for fourier_basis_eval::<f64> using hand-computed values
/// (an INDEPENDENT oracle, not a self-comparison): with period=1 and t_min=0 the
/// harmonic columns are sin(2πt) / cos(2πt), whose values at t ∈ {0, ¼, ½, ¾} are
/// exactly known. Guards the f64 output against a body regression.
#[test]
fn test_fourier_basis_eval_f64_known_answer() {
    use super::fourier::fourier_basis_eval;
    let t = vec![0.0, 0.25, 0.5, 0.75];
    let n = t.len();
    let nbasis = 3; // [DC, sin(2πt), cos(2πt)]
    let basis: Vec<f64> = fourier_basis_eval::<f64>(&t, nbasis, 1.0, 0.0);

    // Column 0: DC = 1 everywhere.
    for i in 0..n {
        assert!(
            (basis[i] - 1.0).abs() < 1e-12,
            "DC col at {i} = {}",
            basis[i]
        );
    }
    // Column 1: sin(2πt) at t=0,¼,½,¾ → 0, 1, 0, -1.
    let sin_expected = [0.0, 1.0, 0.0, -1.0];
    for i in 0..n {
        assert!(
            (basis[i + n] - sin_expected[i]).abs() < 1e-12,
            "sin col at {i} = {}",
            basis[i + n]
        );
    }
    // Column 2: cos(2πt) → 1, 0, -1, 0.
    let cos_expected = [1.0, 0.0, -1.0, 0.0];
    for i in 0..n {
        assert!(
            (basis[i + 2 * n] - cos_expected[i]).abs() < 1e-12,
            "cos col at {i} = {}",
            basis[i + 2 * n]
        );
    }
}

/// Forward-mode gradient check: tangent from fourier_basis_eval<Dual> + inner_product<Dual>
/// matches central finite difference within 1e-6 for each evaluation point t[i].
#[test]
fn test_fourier_inner_product_objective_dual() {
    use super::fourier::fourier_basis_eval;
    use crate::autodiff::Dual;

    let t_f64: Vec<f64> = (0..8).map(|i| i as f64 / 7.0).collect();
    let n = t_f64.len();
    let nbasis = 5;
    let period = 1.0;
    let t_min = 0.0;
    // A middle harmonic column (a sin/cos, not the DC column 0)
    let col_j = 2;
    let argvals: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
    let curve: Vec<f64> = (0..n).map(|i| 0.3 + 0.1 * i as f64).collect();

    let obj_f64 = |t: &[f64]| -> f64 {
        let basis = fourier_basis_eval(t, nbasis, period, t_min);
        let col: Vec<f64> = (0..n).map(|ti| basis[ti + col_j * n]).collect();
        crate::utility::inner_product(&col, &curve, &argvals)
    };

    let h = 1e-6_f64;
    for seed_idx in 0..n {
        let t_dual: Vec<Dual> = t_f64
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                if i == seed_idx {
                    Dual::seed(v)
                } else {
                    Dual::constant(v)
                }
            })
            .collect();

        let basis_dual = fourier_basis_eval(&t_dual, nbasis, period, t_min);
        let col_dual: Vec<Dual> = (0..n).map(|ti| basis_dual[ti + col_j * n]).collect();
        let curve_lifted: Vec<Dual> = curve.iter().map(|&v| Dual::constant(v)).collect();
        let (_, tangent) =
            crate::utility::inner_product(&col_dual, &curve_lifted, &argvals).extract();

        let mut t_plus = t_f64.clone();
        let mut t_minus = t_f64.clone();
        t_plus[seed_idx] += h;
        t_minus[seed_idx] -= h;
        let fd = (obj_f64(&t_plus) - obj_f64(&t_minus)) / (2.0 * h);

        let tol = 1e-6 * (1.0 + fd.abs());
        assert!(
            (tangent - fd).abs() <= tol,
            "Dual: t[{seed_idx}] tangent={tangent} vs FD={fd}, diff={}, tol={tol}",
            (tangent - fd).abs()
        );
    }
}

/// Reverse-mode gradient check: vjp gradient on all t coordinates from the combined
/// fourier + inner_product objective matches central FD within 1e-6 for each coordinate.
#[test]
fn test_fourier_inner_product_objective_var() {
    use super::fourier::fourier_basis_eval;
    use crate::autodiff::{vjp, Scalar, Var};

    let t_f64: Vec<f64> = (0..8).map(|i| i as f64 / 7.0).collect();
    let n = t_f64.len();
    let nbasis = 5;
    let period = 1.0;
    let t_min = 0.0;
    let col_j = 2;
    let argvals: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
    let curve: Vec<f64> = (0..n).map(|i| 0.3 + 0.1 * i as f64).collect();

    let obj_f64 = |t: &[f64]| -> f64 {
        let basis = fourier_basis_eval(t, nbasis, period, t_min);
        let col: Vec<f64> = (0..n).map(|ti| basis[ti + col_j * n]).collect();
        crate::utility::inner_product(&col, &curve, &argvals)
    };

    let argvals_clone = argvals.clone();
    let curve_clone = curve.clone();
    let (_, grad) = vjp(
        |t: &[Var]| {
            let basis = fourier_basis_eval(t, nbasis, period, t_min);
            let col: Vec<Var> = (0..n).map(|ti| basis[ti + col_j * n]).collect();
            let curve_lifted: Vec<Var> = curve_clone
                .iter()
                .map(|&v| <Var as Scalar>::from_f64(v))
                .collect();
            crate::utility::inner_product(&col, &curve_lifted, &argvals_clone)
        },
        &t_f64,
    );

    let h = 1e-6_f64;
    for idx in 0..n {
        let mut t_plus = t_f64.clone();
        let mut t_minus = t_f64.clone();
        t_plus[idx] += h;
        t_minus[idx] -= h;
        let fd = (obj_f64(&t_plus) - obj_f64(&t_minus)) / (2.0 * h);

        let tol = 1e-6 * (1.0 + fd.abs());
        assert!(
            (grad[idx] - fd).abs() <= tol,
            "Var: grad[{idx}]={} vs FD={fd}, diff={}, tol={tol}",
            grad[idx],
            (grad[idx] - fd).abs()
        );
    }
}

// ============== P-spline GCV selection tests ==============

/// Create sine data matrix (n=3 curves) for GCV tests.
fn sine_data(t: &[f64]) -> FdMatrix {
    let n = 3;
    let m = t.len();
    let flat: Vec<f64> = (0..n)
        .flat_map(|i| {
            t.iter()
                .map(move |&ti| (2.0 * PI * (1.0 + i as f64) * ti).sin())
        })
        .collect();
    make_matrix(&flat, n, m)
}

#[test]
fn pspline_fit_gcv_selects_lambda() {
    let t: Vec<f64> = (0..100).map(|i| i as f64 / 99.0).collect();
    let data = sine_data(&t);
    let result = pspline_fit_gcv(&data, &t, 15, 2).unwrap();
    // Should produce a valid fit with finite GCV
    assert!(result.gcv.is_finite());
    assert!(result.gcv > 0.0);
    assert_eq!(result.fitted.shape(), (3, 100));
}

#[test]
fn pspline_fit_gcv_beats_extremes() {
    let t: Vec<f64> = (0..60).map(|i| i as f64 / 59.0).collect();
    let data = sine_data(&t);
    let gcv_result = pspline_fit_gcv(&data, &t, 12, 2).unwrap();

    // GCV-selected lambda should produce lower or equal GCV than extremes
    let low_lambda = pspline_fit(&data, &t, 12, 1e-8, 2).unwrap();
    let high_lambda = pspline_fit(&data, &t, 12, 1e8, 2).unwrap();

    assert!(gcv_result.gcv <= low_lambda.gcv + 1e-10);
    assert!(gcv_result.gcv <= high_lambda.gcv + 1e-10);
}

// ============== Explicit projection domain (GH #114) ==============

fn issue114_curve(t: &[f64]) -> Vec<f64> {
    t.iter().map(|&s| (2.0 * PI * s).sin() + s).collect()
}

#[test]
fn test_with_range_none_is_bit_identical() {
    // Non-uniform grid on [0.2, 1.7] with 3 curves.
    let t: Vec<f64> = (0..60)
        .map(|j| {
            let u = j as f64 / 59.0;
            0.2 + 1.5 * u * u
        })
        .collect();
    let mut data = FdMatrix::zeros(3, 60);
    for i in 0..3 {
        for j in 0..60 {
            data[(i, j)] = (3.0 * t[j] + i as f64).sin() + 0.1 * i as f64 * t[j];
        }
    }
    for bt in [ProjectionBasisType::Bspline, ProjectionBasisType::Fourier] {
        for nbasis in [3, 7, 12] {
            let a = fdata_to_basis(&data, &t, nbasis, bt).unwrap();
            let b = fdata_to_basis_with_range(&data, &t, nbasis, bt, None).unwrap();
            let c = fdata_to_basis_with_range(&data, &t, nbasis, bt, Some((0.2, t[59]))).unwrap();
            assert_eq!(a.coefficients, b.coefficients);
            assert_eq!(a.coefficients, c.coefficients);
            assert_eq!(a.domain, (0.2, t[59]));
            assert_eq!(b.domain, a.domain);
            let ra = basis_to_fdata(&a.coefficients, &t, nbasis, bt);
            let rb = basis_to_fdata_with_range(&a.coefficients, &t, nbasis, bt, None);
            let rc = basis_to_fdata_with_range(&a.coefficients, &t, nbasis, bt, Some(a.domain));
            assert_eq!(ra, rb);
            assert_eq!(ra, rc);
        }
    }
}

/// The issue's reproducer: fitting on [0, 1] and reconstructing on [0, 0.5] with the
/// grid-span convention returns x(2s); with the recorded domain it returns x(s).
#[test]
fn test_with_range_reconstructs_on_sub_grid() {
    let t = uniform_grid(101);
    let x = issue114_curve(&t);
    let data = FdMatrix::from_column_major(x.clone(), 1, 101).unwrap();
    let sub = &t[..51];

    let fit = fdata_to_basis(&data, &t, 12, ProjectionBasisType::Bspline).unwrap();
    let stretched = basis_to_fdata(&fit.coefficients, sub, 12, ProjectionBasisType::Bspline);
    let x2s = issue114_curve(&sub.iter().map(|&s| 2.0 * s).collect::<Vec<_>>());
    let err_2s = (0..51)
        .map(|j| (stretched[(0, j)] - x2s[j]).abs())
        .fold(0.0, f64::max);
    assert!(
        err_2s < 1e-2,
        "grid-span convention reconstructs x(2s): {err_2s}"
    );

    let rec = basis_to_fdata_with_range(
        &fit.coefficients,
        sub,
        12,
        ProjectionBasisType::Bspline,
        Some(fit.domain),
    );
    let err = (0..51)
        .map(|j| (rec[(0, j)] - x[j]).abs())
        .fold(0.0, f64::max);
    assert!(err < 1e-2, "explicit domain reconstructs x(s): {err}");

    // Fourier: a periodic signal on [0, 1], reconstructed on [0.25, 0.75].
    let xf: Vec<f64> = t
        .iter()
        .map(|&s| (2.0 * PI * s).sin() + 0.5 * (4.0 * PI * s).cos())
        .collect();
    let dataf = FdMatrix::from_column_major(xf.clone(), 1, 101).unwrap();
    let fitf =
        fdata_to_basis_with_range(&dataf, &t, 5, ProjectionBasisType::Fourier, None).unwrap();
    let mid = &t[25..76];
    let recf = basis_to_fdata_with_range(
        &fitf.coefficients,
        mid,
        5,
        ProjectionBasisType::Fourier,
        Some(fitf.domain),
    );
    let errf = (0..51)
        .map(|j| (recf[(0, j)] - xf[25 + j]).abs())
        .fold(0.0, f64::max);
    assert!(
        errf < 1e-10,
        "Fourier with explicit domain is exact: {errf}"
    );
}

#[test]
fn test_with_range_rejects_invalid_range() {
    let t = uniform_grid(20);
    let data = FdMatrix::from_column_major(sine_wave(&t, 1.0), 1, 20).unwrap();
    let bt = ProjectionBasisType::Bspline;
    assert!(fdata_to_basis_with_range(&data, &t, 8, bt, Some((0.1, 1.0))).is_none());
    assert!(fdata_to_basis_with_range(&data, &t, 8, bt, Some((1.0, 0.0))).is_none());
    assert!(fdata_to_basis_with_range(&data, &t, 8, bt, Some((0.0, f64::NAN))).is_none());
    let fit = fdata_to_basis_with_range(&data, &t, 8, bt, Some((-1.0, 2.0))).unwrap();
    assert_eq!(fit.domain, (-1.0, 2.0));
    let out = basis_to_fdata_with_range(&fit.coefficients, &[2.5], 8, bt, Some(fit.domain));
    assert_eq!(out.shape(), (0, 0));
}
