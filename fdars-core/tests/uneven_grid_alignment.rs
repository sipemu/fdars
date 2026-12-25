//! Elastic alignment on unevenly spaced grids (GH #139).
//!
//! Every result is compared with a known answer or with the same analysis on a fine even grid over
//! the same domain. fdasrvf and fdasrsf are no reference here: both treat every grid as even.
//!
//! `UNEVEN_REPORT=1 cargo test --test uneven_grid_alignment -- --nocapture` prints the errors
//! instead of checking them.

use fdars_core::alignment::{
    amplitude_distance, elastic_align_pair, karcher_mean, karcher_mean_nd,
    karcher_mean_nd_with_config, karcher_mean_with_config, phase_distance_pair,
    tsrvf_from_alignment, warp_complexity, warp_smoothness, KarcherMeanResult, WarpOptimConfig,
};
use fdars_core::elastic_fpca::{horiz_fpca, joint_fpca, vert_fpca};
use fdars_core::elastic_regression::{elastic_pcr, elastic_regression, PcaMethod};
use fdars_core::matrix::{FdCurveSet, FdMatrix};
use fdars_core::tolerance::{elastic_tolerance_band, phase_tolerance_band, BandType};
use fdars_core::warping::phase_distance;

use std::any::Any;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

const N: usize = 8;
const GRIDS: [&str; 4] = ["square", "gap", "jitter", "shifted"];
const SIZES: [usize; 2] = [31, 81];
const FINE: usize = 161;

fn even(m: usize, start: f64, end: f64) -> Vec<f64> {
    (0..m)
        .map(|j| start + (end - start) * j as f64 / (m - 1) as f64)
        .collect()
}

/// Strictly increasing uneven grid of `m` points.
fn grid(kind: &str, m: usize) -> Vec<f64> {
    let unit = even(m, 0.0, 1.0);
    match kind {
        "square" => unit.iter().map(|s| s * s).collect(),
        // An even grid with 4 successive points missing.
        "gap" => {
            let (all, first) = (even(m + 4, 0.0, 1.0), (m + 4) * 2 / 5);
            let keep = |j: usize| j < first || j >= first + 4;
            (0..m + 4).filter(|&j| keep(j)).map(|j| all[j]).collect()
        }
        // Interior points moved by up to 0.35 steps.
        "jitter" => {
            let step = 1.0 / (m - 1) as f64;
            let mut state = 2024_u64;
            unit.iter()
                .enumerate()
                .map(|(j, s)| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    let u = (state >> 33) as f64 / (1_u64 << 31) as f64 - 0.5;
                    if j == 0 || j == m - 1 {
                        *s
                    } else {
                        s + 0.7 * u * step
                    }
                })
                .collect()
        }
        // Domain [10, 14], steps growing by a factor of 3.
        "shifted" => unit.iter().map(|s| 10.0 + 2.0 * (s + s * s)).collect(),
        _ => unreachable!(),
    }
}

fn domain(t: &[f64]) -> f64 {
    t[t.len() - 1] - t[0]
}

fn to_unit(t: &[f64], values: &[f64]) -> Vec<f64> {
    values.iter().map(|v| (v - t[0]) / domain(t)).collect()
}

fn template(s: f64) -> f64 {
    let bump = |c: f64, w: f64| (-((s - c) / w).powi(2)).exp();
    bump(0.3, 0.12) + 0.6 * bump(0.72, 0.13) + 0.3 * s
}

/// Phase of curve `i`: its warp is `s + phase * s * (1 - s)`.
fn phase(i: usize) -> f64 {
    (i as f64 + 0.5) / N as f64 - 0.5
}

/// Curves `a_i * f(gamma_i(s))` with known warps.
fn warped_curves(t: &[f64]) -> FdMatrix {
    let s = to_unit(t, t);
    let mut data = FdMatrix::zeros(N, t.len());
    for i in 0..N {
        let amplitude = 1.0 + 0.25 * (i as f64 * 2.4).sin();
        for (j, s) in s.iter().enumerate() {
            data[(i, j)] = amplitude * template(s + phase(i) * s * (1.0 - s));
        }
    }
    data
}

fn identical_curves(t: &[f64], n: usize) -> FdMatrix {
    let s = to_unit(t, t);
    let mut data = FdMatrix::zeros(n, t.len());
    for i in 0..n {
        for (j, s) in s.iter().enumerate() {
            data[(i, j)] = template(*s);
        }
    }
    data
}

/// Row `i` of `x` and `y` as curve `i` in the plane.
fn curve_sets(x: &FdMatrix, y: &FdMatrix) -> Vec<FdCurveSet> {
    let row = |mat: &FdMatrix, i: usize| FdMatrix::from_slice(&mat.row(i), 1, mat.ncols()).unwrap();
    (0..x.nrows())
        .map(|i| FdCurveSet::from_dims(vec![row(x, i), row(y, i)]).unwrap())
        .collect()
}

fn response() -> Vec<f64> {
    (0..N)
        .map(|i| (i as f64 * 2.4).sin() + 1.5 * phase(i) + 0.1 * (i as f64 * 5.1).cos())
        .collect()
}

fn interpolate(x: &[f64], y: &[f64], at: f64) -> f64 {
    let j = x.partition_point(|v| *v <= at).clamp(1, x.len() - 1);
    y[j - 1] + (y[j] - y[j - 1]) * (at - x[j - 1]) / (x[j] - x[j - 1])
}

/// L2 distance per unit of time between `y` on `t` and `y_ref` on `t_ref`.
fn l2_error(t: &[f64], y: &[f64], t_ref: &[f64], y_ref: &[f64]) -> f64 {
    let sq: Vec<f64> = t
        .iter()
        .zip(y)
        .map(|(t, y)| (y - interpolate(t_ref, y_ref, *t)).powi(2))
        .collect();
    let sum: f64 = (1..t.len())
        .map(|j| 0.5 * (sq[j] + sq[j - 1]) * (t[j] - t[j - 1]))
        .sum();
    (sum / domain(t)).sqrt()
}

fn max_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

/// Relative error of a vector that is determined up to its sign.
fn error_up_to_sign(a: &[f64], b: &[f64]) -> f64 {
    let norm = |f: &dyn Fn(usize) -> f64| (0..a.len()).map(|i| f(i).powi(2)).sum::<f64>().sqrt();
    norm(&|i| a[i] - b[i]).min(norm(&|i| a[i] + b[i])) / norm(&|i| b[i])
}

type Cache = Mutex<HashMap<(String, Vec<u64>), &'static OnceLock<Box<dyn Any + Send + Sync>>>>;

/// `f()`, computed once for each `name` and grid.
fn cached<T: Clone + Send + Sync + 'static>(name: &str, t: &[f64], f: impl FnOnce() -> T) -> T {
    static CACHE: OnceLock<Cache> = OnceLock::new();
    let key = (name.to_string(), t.iter().map(|v| v.to_bits()).collect());
    let cell: &'static OnceLock<_> = CACHE
        .get_or_init(Cache::default)
        .lock()
        .unwrap()
        .entry(key)
        .or_insert_with(|| Box::leak(Box::default()));
    let value = cell.get_or_init(|| Box::new(f()));
    value.downcast_ref::<T>().unwrap().clone()
}

fn mean_of(t: &[f64]) -> KarcherMeanResult {
    cached("mean", t, || {
        karcher_mean(&warped_curves(t), t, 8, 1e-5, 0.0)
    })
}

/// `errors[k]` belongs to `SIZES[k]`: the last one is below `bound` and below `ratio` times the
/// first one.
fn check(name: &str, kind: &str, errors: &[f64], bound: f64, ratio: f64) {
    if std::env::var_os("UNEVEN_REPORT").is_some() {
        let shown: Vec<String> = errors.iter().map(|e| format!("{e:.2e}")).collect();
        println!("REPORT {name:22} {kind:8} {}", shown.join("  "));
        return;
    }
    let last = errors[errors.len() - 1];
    assert!(last < bound, "{name} on {kind}: {errors:?}");
    assert!(last < ratio * errors[0], "{name} on {kind}: {errors:?}");
}

/// All errors are at the level of rounding.
fn check_exact(name: &str, kind: &str, errors: &[f64]) {
    check(name, kind, errors, 1e-10, f64::INFINITY);
}

/// Errors of `f(t, t_ref)` for the grid sizes; `t_ref` is the fine even grid on the same domain.
fn errors(kind: &str, f: impl FnMut(&[f64], &[f64]) -> f64) -> Vec<f64> {
    errors_at(&SIZES, kind, f)
}

fn errors_at(sizes: &[usize], kind: &str, mut f: impl FnMut(&[f64], &[f64]) -> f64) -> Vec<f64> {
    sizes
        .iter()
        .map(|&m| {
            let t = grid(kind, m);
            f(&t, &even(FINE, t[0], t[t.len() - 1]))
        })
        .collect()
}

#[test]
fn identical_curves_have_the_curve_as_mean_and_identity_warps() {
    for kind in GRIDS {
        let err = errors(kind, |t, _| {
            let data = identical_curves(t, 3);
            let r = karcher_mean(&data, t, 10, 1e-4, 0.0);
            for i in 0..3 {
                let gamma = r.gammas.row(i);
                let off = max_diff(&gamma, t) / domain(t);
                if std::env::var_os("UNEVEN_REPORT").is_none() {
                    assert!(
                        off < 1e-12,
                        "{kind}: warp differs from the identity by {off}"
                    );
                } else if i == 0 {
                    println!("REPORT identical, warps       {kind:8} {off:.2e}");
                }
            }
            max_diff(&r.mean, &data.row(0))
        });
        check("identical, mean", kind, &err, 0.02, 0.4);
    }
}

#[test]
fn identical_curves_in_two_dimensions() {
    for kind in GRIDS {
        let err = errors(kind, |t, _| {
            let x = identical_curves(t, 3);
            let mut y = x.clone();
            let s = to_unit(t, t);
            for i in 0..3 {
                for (j, s) in s.iter().enumerate() {
                    y[(i, j)] = (5.0 * s).sin();
                }
            }
            let set = curve_sets(&x, &y);
            let r = karcher_mean_nd(&set, t, 10, 1e-4, 0.0).unwrap();
            assert!(max_diff(&r.gammas.row(0), t) / domain(t) < 1e-12, "{kind}");
            max_diff(&r.mean[0], &x.row(0)).max(max_diff(&r.mean[1], &y.row(0)))
        });
        check_exact("identical 2-D, mean", kind, &err);
    }
}

#[test]
fn mean_and_warps_agree_with_a_fine_even_grid() {
    for kind in GRIDS {
        let mut warp_errors = Vec::new();
        let mean_errors: Vec<f64> = SIZES
            .iter()
            .map(|&m| {
                let t = grid(kind, m);
                let fine = even(FINE, t[0], t[m - 1]);
                let (r, reference) = (mean_of(&t), mean_of(&fine));
                let worst = (0..N)
                    .map(|i| l2_error(&t, &r.gammas.row(i), &fine, &reference.gammas.row(i)))
                    .fold(0.0, f64::max);
                warp_errors.push(worst / domain(&t));
                l2_error(&t, &r.mean, &fine, &reference.mean)
            })
            .collect();
        check("warped, mean", kind, &mean_errors, 0.03, 0.5);
        check("warped, warps", kind, &warp_errors, 0.012, 0.7);
    }
}

#[test]
fn tsrvf_agrees_with_a_fine_even_grid() {
    for kind in GRIDS {
        let err = errors(kind, |t, fine| {
            let run = |t: &[f64]| tsrvf_from_alignment(&mean_of(t), t);
            let (r, reference) = (run(t), run(fine));
            (0..N)
                .map(|i| {
                    let a = r.tangent_vectors.row(i);
                    l2_error(t, &a, fine, &reference.tangent_vectors.row(i)) * domain(t).sqrt()
                })
                .fold(0.0, f64::max)
        });
        check("tsrvf", kind, &err, 0.1, 0.8);
    }
}

#[test]
fn identity_warp_has_no_phase() {
    for kind in GRIDS {
        for m in [5, 40, 81] {
            let t = grid(kind, m);
            let results = [
                phase_distance(&t, &t),
                warp_complexity(&t, &t),
                warp_smoothness(&t, &t),
            ];
            if std::env::var_os("UNEVEN_REPORT").is_some() {
                println!("REPORT identity warp {kind} {m} {results:?}");
                continue;
            }
            // acos(1 - eps) is of the order of sqrt(eps).
            assert!(results[0] < 1e-7, "{kind} {m}: {results:?}");
            assert!(results[1] < 1e-7, "{kind} {m}: {results:?}");
            assert!(results[2] < 1e-15, "{kind} {m}: {results:?}");
        }
    }
}

/// `gamma(s) = s + c s (1 - s)`: `sqrt(gamma')` integrates to `((1+c)^1.5 - (1-c)^1.5) / (3c)`, and
/// `gamma'' = -2c`.
#[test]
fn phase_distance_and_smoothness_of_a_known_warp() {
    let c: f64 = 0.6;
    let inner = ((1.0 + c).powf(1.5) - (1.0 - c).powf(1.5)) / (3.0 * c);
    for kind in GRIDS {
        let warp = |t: &[f64]| -> Vec<f64> {
            let s = to_unit(t, t);
            s.iter()
                .map(|s| t[0] + domain(t) * (s + c * s * (1.0 - s)))
                .collect()
        };
        let err = errors(kind, |t, _| {
            (phase_distance(&warp(t), t) - inner.acos()).abs()
        });
        check("known warp, distance", kind, &err, 0.0002, 0.3);
        let err = errors(kind, |t, _| {
            (warp_smoothness(&warp(t), t) * domain(t) / (4.0 * c * c) - 1.0).abs()
        });
        check_exact("known warp, smoothness", kind, &err);
    }
}

#[test]
fn distances_agree_with_a_fine_even_grid() {
    for kind in GRIDS {
        let ends = |t: &[f64]| {
            let mut second = warped_curves(t).row(N - 1);
            for (v, s) in second.iter_mut().zip(to_unit(t, t)) {
                *v += 0.8 * (4.0 * s).sin();
            }
            (warped_curves(t).row(0), second)
        };
        let distance = |t: &[f64]| {
            let (a, b) = ends(t);
            elastic_align_pair(&a, &b, t, 0.0).distance
        };
        let amplitude = |t: &[f64]| {
            let (a, b) = ends(t);
            amplitude_distance(&a, &b, t, 0.0)
        };
        let phase = |t: &[f64]| {
            let (a, b) = ends(t);
            phase_distance_pair(&a, &b, t, 0.0)
        };
        let err = errors(kind, |t, fine| (distance(t) / distance(fine) - 1.0).abs());
        check("pair distance", kind, &err, 0.35, 1.01);
        let err = errors(kind, |t, fine| (amplitude(t) / amplitude(fine) - 1.0).abs());
        check("amplitude distance", kind, &err, 0.35, 1.01);
        let err = errors(kind, |t, fine| (phase(t) / phase(fine) - 1.0).abs());
        check("phase distance", kind, &err, 0.07, 0.8);
    }
}

/// First eigenvalue and scores per grid point, which do not depend on the grid.
fn fpca_error(
    t: &[f64],
    fine: &[f64],
    run: impl Fn(&KarcherMeanResult, &[f64]) -> (f64, Vec<f64>),
) -> (f64, f64) {
    let (value, scores) = run(&mean_of(t), t);
    let (value_ref, scores_ref) = run(&mean_of(fine), fine);
    let (m, m_ref) = (t.len() as f64, fine.len() as f64);
    let scale = (m_ref / m).sqrt();
    let scores: Vec<f64> = scores.iter().map(|s| s * scale).collect();
    (
        (value / m / (value_ref / m_ref) - 1.0).abs(),
        error_up_to_sign(&scores, &scores_ref),
    )
}

#[test]
fn elastic_fpca_agrees_with_a_fine_even_grid() {
    type Fit = fn(&KarcherMeanResult, &[f64]) -> (f64, Vec<f64>);
    let methods: [(&str, Fit); 3] = [
        ("vertical", |k, t| {
            let r = vert_fpca(k, t, 2).unwrap();
            (r.eigenvalues[0], r.scores.column(0).to_vec())
        }),
        ("horizontal", |k, t| {
            let r = horiz_fpca(k, t, 2).unwrap();
            (r.eigenvalues[0], r.scores.column(0).to_vec())
        }),
        // A fixed balance keeps the split between amplitude and phase the same on all grids. The
        // level of the curve is one more entry, so the joint result varies slightly with m.
        ("joint", |k, t| {
            let r = joint_fpca(k, t, 2, Some(1.0)).unwrap();
            (r.eigenvalues[0], r.scores.column(0).to_vec())
        }),
    ];
    for kind in GRIDS {
        for (name, run) in methods {
            let mut score_errors = Vec::new();
            let value_errors = errors(kind, |t, fine| {
                let (value, scores) = fpca_error(t, fine, run);
                score_errors.push(scores);
                value
            });
            check(&format!("{name} eigenvalue"), kind, &value_errors, 0.1, 1.0);
            check(&format!("{name} scores"), kind, &score_errors, 0.13, 1.0);
        }
    }
}

/// The eigenfunctions have `sum_j w_j phi_j^2 = 1` with the relative cell widths `w`.
#[test]
fn eigenfunctions_agree_with_a_fine_even_grid() {
    let first = |mat: &FdMatrix| {
        let scale = (mat.ncols() as f64).sqrt();
        let row: Vec<f64> = mat.row(0).iter().map(|v| v * scale).collect();
        row
    };
    let error = |t: &[f64], a: &[f64], fine: &[f64], b: &[f64]| {
        let flipped: Vec<f64> = b.iter().map(|v| -v).collect();
        l2_error(t, a, fine, b).min(l2_error(t, a, fine, &flipped))
    };
    for kind in GRIDS {
        let err = errors(kind, |t, fine| {
            let run = |t: &[f64]| {
                let r = vert_fpca(&mean_of(t), t, 1).unwrap().eigenfunctions_q;
                let mut q = FdMatrix::zeros(1, t.len());
                (0..t.len()).for_each(|j| q[(0, j)] = r[(0, j)]);
                first(&q)
            };
            error(t, &run(t), fine, &run(fine))
        });
        check("vertical function", kind, &err, 0.4, 0.9);
        let err = errors(kind, |t, fine| {
            let run = |t: &[f64]| first(&horiz_fpca(&mean_of(t), t, 1).unwrap().eigenfunctions_psi);
            error(t, &run(t), fine, &run(fine))
        });
        check("horizontal function", kind, &err, 0.25, 0.9);
    }
}

#[test]
fn elastic_regression_and_pcr_agree_with_a_fine_even_grid() {
    let y = response();
    for kind in GRIDS {
        let err = errors(kind, |t, fine| {
            let run = |t: &[f64]| {
                cached("pcr", t, || {
                    elastic_pcr(&warped_curves(t), &y, t, 1, PcaMethod::Joint, 0.0, 8, 1e-5)
                        .unwrap()
                        .fitted_values
                })
            };
            max_diff(&run(t), &run(fine))
        });
        // One score with a free scale: small already on 31 points, and before GH #139 as well.
        check("pcr", kind, &err, 0.11, f64::INFINITY);
        // Over [10, 14] this method depends strongly on the grid even if it is evenly spaced, so
        // the grids are rescaled to [0, 1].
        let fit = |t: &[f64]| {
            cached("regression", t, || {
                let unit = to_unit(t, t);
                let fit = elastic_regression(&warped_curves(t), &y, &unit, 4, 0.1, 5, 1e-6);
                let fit = fit.unwrap();
                (fit.beta, fit.fitted_values)
            })
        };
        // The fitted values are the responses on every grid (GH #159), so they say nothing about the
        // grid, but beta does. Taking the grids for even ones gives errors of beta of 0.16 (square)
        // and 0.23 (gap), and a ratio of 0.63 (shifted). For jitter it makes no difference.
        let err = errors_at(&[31, 121], kind, |t, fine| {
            let ((beta, _), (beta_ref, _)) = (fit(t), fit(fine));
            let norm = l2_error(fine, &beta_ref, fine, &vec![0.0; fine.len()]);
            l2_error(t, &beta, fine, &beta_ref) / norm
        });
        check("elastic regression", kind, &err, 0.14, 0.5);
        let err = errors_at(&[31, 121], kind, |t, fine| {
            max_diff(&fit(t).1, &fit(fine).1)
        });
        check("regression, fitted", kind, &err, 1e-3, f64::INFINITY);
    }
}

#[test]
fn tolerance_bands_agree_with_a_fine_even_grid() {
    for kind in GRIDS {
        let bound = |t: &[f64], a: &[f64], fine: &[f64], b: &[f64]| l2_error(t, a, fine, b);
        let err = errors(kind, |t, fine| {
            let run = |t: &[f64]| {
                let data = warped_curves(t);
                cached("elastic", t, || {
                    elastic_tolerance_band(&data, t, 1, 200, 0.9, BandType::Pointwise, 8, 7)
                        .unwrap()
                })
            };
            let (a, b) = (run(t), run(fine));
            bound(t, &a.lower, fine, &b.lower).max(bound(t, &a.upper, fine, &b.upper))
        });
        check("elastic tolerance", kind, &err, 0.04, 1.0);
        let err = errors(kind, |t, fine| {
            let run = |t: &[f64]| {
                let data = warped_curves(t);
                cached("phase", t, || {
                    phase_tolerance_band(&data, t, 1, 200, 0.9, BandType::Pointwise, 8, 7).unwrap()
                })
            };
            let (a, b) = (run(t), run(fine));
            bound(t, &a.gamma_lower, fine, &b.gamma_lower).max(bound(
                t,
                &a.gamma_upper,
                fine,
                &b.gamma_upper,
            )) / domain(t)
        });
        check("phase tolerance", kind, &err, 0.02, 0.9);
    }
}

/// Pruning the dynamic program does not change the mean (GH #66), here on uneven grids.
#[test]
fn pruned_mean_is_bit_identical_to_the_unpruned_one() {
    for kind in GRIDS {
        let t = grid(kind, 41);
        let data = warped_curves(&t);
        let set = curve_sets(&data, &identical_curves(&t, N));
        for base in [WarpOptimConfig::default(), WarpOptimConfig::legacy()] {
            for (lambda, band) in [(0.0, 0.0), (0.25, 0.0), (0.0, 0.1)] {
                let mut pruned = base.clone();
                pruned.lambda = lambda;
                pruned.band_frac = band;
                pruned.dp_prune = true;
                let mut full = pruned.clone();
                full.dp_prune = false;
                let run = |c| karcher_mean_with_config(&data, &t, 6, 1e-4, c).unwrap();
                assert_eq!(run(&pruned), run(&full), "{kind} {lambda} {band}");
                let run = |c| karcher_mean_nd_with_config(&set, &t, 6, 1e-4, c).unwrap();
                assert_eq!(run(&pruned), run(&full), "{kind} {lambda} {band}");
            }
        }
    }
}
