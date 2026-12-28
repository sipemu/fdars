//! Varimax rotation of functional principal components (GH #132).

use fdars_core::matrix::FdMatrix;
use fdars_core::regression::{fdata_to_pc, FpcaResult};
use fdars_core::varimax::{varimax_fpca, VarimaxResult};
use fdars_core::FdarError;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

fn grid(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1) as f64).collect()
}

/// Curves with the coefficients `c(i, k)` for the functions `f(k, t)`, `k < p`.
fn curves(
    n: usize,
    t: &[f64],
    p: usize,
    c: impl Fn(usize, usize) -> f64,
    f: impl Fn(usize, f64) -> f64,
) -> FdMatrix {
    let mut x = FdMatrix::zeros(n, t.len());
    for i in 0..n {
        for (j, &t) in t.iter().enumerate() {
            x[(i, j)] = (0..p).map(|k| c(i, k) * f(k, t)).sum();
        }
    }
    x
}

/// The curves of the comparison with R.
fn five_functions(k: usize, t: f64) -> f64 {
    match k {
        0 => (-40.0 * (t - 0.2).powi(2)).exp(),
        1 => (-60.0 * (t - 0.5).powi(2)).exp(),
        2 => (-50.0 * (t - 0.8).powi(2)).exp(),
        3 => t,
        _ => (3.0 * t).cos(),
    }
}

fn coefficient(i: usize, k: usize) -> f64 {
    let (i, k1) = ((i + 1) as f64, (k + 1) as f64);
    (1.7 * i * k1 + 0.4 * k1 * k1).sin() * [3.0, 2.2, 1.5, 0.9, 0.5][k]
}

fn weighted_dot(a: &[f64], b: &[f64], w: &[f64]) -> f64 {
    a.iter().zip(b).zip(w).map(|((a, b), w)| a * b * w).sum()
}

/// The varimax criterion, written out.
fn criterion(psi: &[Vec<f64>], w: &[f64]) -> f64 {
    let length: f64 = w.iter().sum();
    psi.iter()
        .map(|p| {
            let squares: Vec<f64> = p.iter().map(|v| v * v).collect();
            let mean = w.iter().zip(&squares).map(|(w, s)| w * s).sum::<f64>() / length;
            w.iter()
                .zip(&squares)
                .map(|(w, s)| w * (s - mean).powi(2))
                .sum::<f64>()
                / length
        })
        .sum()
}

fn columns(x: &FdMatrix, k: usize) -> Vec<Vec<f64>> {
    (0..k).map(|c| x.column(c).to_vec()).collect()
}

/// What holds for every rotation.
fn check_invariants(fpca: &FpcaResult, v: &VarimaxResult, k: usize) {
    let (ncomp, w) = (fpca.rotation.ncols(), &fpca.weights);
    let r = &v.rotation_matrix;
    assert_eq!(r.shape(), (k, k));
    for a in 0..k {
        for b in 0..k {
            let unit = f64::from(u8::from(a == b));
            let dot: f64 = (0..k).map(|c| r[(c, a)] * r[(c, b)]).sum();
            assert!((dot - unit).abs() < 1e-12);
            if a.max(b) < v.n_rotated {
                let dot = weighted_dot(v.fpca.rotation.column(a), v.fpca.rotation.column(b), w);
                assert!((dot - unit).abs() < 1e-9, "{a} {b} {dot}");
            }
        }
    }
    // New components and scores are the old ones times R.
    for c in 0..k {
        for j in 0..w.len() {
            let sum: f64 = (0..k).map(|a| fpca.rotation[(j, a)] * r[(a, c)]).sum();
            assert!((sum - v.fpca.rotation[(j, c)]).abs() < 1e-10 * (1.0 + sum.abs()));
        }
    }
    // The other components keep their bits.
    for c in v.n_rotated..ncomp {
        assert_eq!(fpca.rotation.column(c), v.fpca.rotation.column(c));
        assert_eq!(fpca.scores.column(c), v.fpca.scores.column(c));
        assert_eq!(fpca.singular_values[c], v.fpca.singular_values[c]);
    }
    // Total variance, also over the first k components.
    let df = (fpca.scores.nrows() - 1) as f64;
    for count in [k, ncomp] {
        let old: f64 = fpca.singular_values[..count]
            .iter()
            .map(|s| s * s / df)
            .sum();
        let new: f64 = v.variance[..count].iter().sum();
        assert!((new - old).abs() <= 1e-10 * old, "{new} {old}");
    }
    for c in 0..v.n_rotated {
        assert!((v.fpca.singular_values[c].powi(2) / df / v.variance[c] - 1.0).abs() < 1e-12);
        assert!(c == 0 || v.variance[c] <= v.variance[c - 1] * (1.0 + 1e-8));
    }
    // Reconstruction.
    let size = fpca.singular_values[0].max(1e-300);
    let old = fpca.reconstruct(&fpca.scores, k).unwrap();
    let new = v.fpca.reconstruct(&v.fpca.scores, k).unwrap();
    for (a, b) in old.as_slice().iter().zip(new.as_slice()) {
        assert!((a - b).abs() < 1e-9 * (size + a.abs()));
    }
}

/// Number of components, tolerance for the variances, variances, components at eight points.
type Reference = (usize, f64, Vec<f64>, Vec<[f64; 8]>);

/// R 4.6.2, fda 6.3.0:
///
/// ```r
/// n <- 12; t <- seq(0, 1, length = 1001)
/// co <- outer(1:n, 1:5, function(i, k) sin(1.7*i*k + 0.4*k^2) * c(3, 2.2, 1.5, 0.9, 0.5)[k])
/// base <- cbind(exp(-40*(t-0.2)^2), exp(-60*(t-0.5)^2), exp(-50*(t-0.8)^2), t, cos(3*t))
/// f <- smooth.basis(t, base %*% t(co), create.bspline.basis(c(0, 1), nbasis = 203))$fd
/// p <- pca.fd(f, nharm = 5); v <- varmx.pca.fd(p, nharm = k, nx = 50001)
/// colSums(v$rotmat^2 * p$values[1:k]) * n / (n - 1)
/// eval.fd(c(0, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 1), v$harmonics)
/// ```
///
/// `v$values` itself is not used: it comes from the scores, which R integrates with a relative error of up to 1e-3.
/// The components of `pca.fd` differ by up to 1e-3 from those of the singular value decomposition on the grid in R, before any
/// rotation, so they are compared with this tolerance. The variances depend on the angles and are compared more closely.
/// `varmx` takes angles below 0.0011 / 4 for 0, so with more than two components it stops this far from the maximum.
/// The many points `nx` are needed because R gives the points at the ends too much weight: with the default 501 the
/// angles for `k = 5` differ by up to 0.003.
#[test]
fn rotation_agrees_with_varmx_pca_fd() {
    let t = grid(1001);
    let x = curves(12, &t, 5, coefficient, five_functions);
    let fpca = fdata_to_pc(&x, 5, &t).unwrap();
    let points = [0, 100, 200, 350, 500, 650, 800, 1000];
    // For k = 5 the last two columns of R are exchanged: they are not sorted.
    let reference: [Reference; 3] = [
        (
            2,
            1e-7,
            vec![1.03385826021, 0.44635543427, 0.37111740808],
            vec![
                [
                    0.50201621599,
                    1.53113433851,
                    2.24976936194,
                    0.88101342767,
                    -0.1307931377,
                    -0.03233268223,
                    0.03796526071,
                    -0.00401650797,
                ],
                [
                    -0.03830631297,
                    -0.08232375404,
                    -0.09131309218,
                    0.55609929102,
                    2.04556344422,
                    0.98048820023,
                    1.01308930534,
                    0.5609638564,
                ],
            ],
        ),
        (
            3,
            1e-5,
            vec![1.03382189268, 0.42536730084, 0.39214195254, 0.01682875512],
            vec![
                [
                    0.50365824702,
                    1.53156326731,
                    2.24909998482,
                    0.88364617174,
                    -0.11871101598,
                    -0.0355119894,
                    0.02240054261,
                    -0.01125576984,
                ],
                [
                    0.0695018881,
                    -0.0460499211,
                    -0.12415216662,
                    0.63195773732,
                    2.48271920222,
                    0.62748307998,
                    -0.12178264177,
                    0.0191019689,
                ],
                [
                    -0.18593750803,
                    -0.08257380755,
                    0.02686251369,
                    0.03424880383,
                    -0.12978789852,
                    0.85071942222,
                    2.12880922899,
                    1.03832698283,
                ],
            ],
        ),
        (
            5,
            1e-4,
            vec![
                0.93108069762,
                0.42312646779,
                0.32290232605,
                0.10869702021,
                0.08557462092,
            ],
            vec![
                [
                    -0.70281754674,
                    1.14768579085,
                    2.55743987808,
                    0.5645446312,
                    0.01326504536,
                    -0.20219873839,
                    0.05491048093,
                    -0.06941316596,
                ],
                [
                    -0.18232043852,
                    -0.10115361589,
                    -0.02105540047,
                    0.55294000816,
                    2.53471148802,
                    0.57263140428,
                    -0.02711430154,
                    -0.15627419709,
                ],
                [
                    -0.01498596278,
                    0.03967624746,
                    0.05361364885,
                    -0.1716087609,
                    0.00361519607,
                    0.52956604431,
                    2.59844839512,
                    -0.64667255926,
                ],
                [
                    3.73445427826,
                    1.41638738515,
                    -0.56357658639,
                    1.08049389337,
                    -0.41652848768,
                    0.45205160259,
                    -0.07577435649,
                    0.00117351528,
                ],
                [
                    -0.11767786216,
                    -0.18077189432,
                    -0.11365220532,
                    0.51300257877,
                    -0.39397159773,
                    0.90070856222,
                    -0.53197452553,
                    3.83422686953,
                ],
            ],
        ),
    ];
    for (k, tolerance, variance, harmonics) in reference {
        let v = varimax_fpca(&fpca, k).unwrap();
        assert!(v.converged);
        assert_eq!(v.n_rotated, k);
        check_invariants(&fpca, &v, k);
        for (a, b) in v.variance.iter().zip(&variance) {
            assert!((a - b).abs() < tolerance, "{k}: {a} {b}");
        }
        for (c, harmonic) in harmonics.iter().enumerate() {
            for (&j, b) in points.iter().zip(harmonic) {
                let a = v.fpca.rotation[(j, c)];
                assert!((a - b).abs() < 1.5e-3, "{k} {c} {j}: {a} {b}");
            }
        }
    }
}

/// Uneven grid: steps between 1 and 9 times the smallest one.
fn uneven(m: usize) -> Vec<f64> {
    let t = grid(m);
    t.iter().map(|t| 0.2 * t + 0.8 * t * t).collect()
}

/// For two components the criterion is a function of one angle. A fine search over all angles is the reference.
#[test]
fn two_components_against_a_search_over_the_angle() {
    for t in [grid(101), uneven(120)] {
        for seed in 0..8 {
            let s = seed as f64;
            let c = |i: usize, k: usize| ((i as f64 + 1.3 * s) * (1.1 + k as f64) + s).sin();
            let f = |k: usize, t: f64| match (seed % 4, k) {
                // Bumps; bumps that overlap; polynomials; waves with several extrema.
                (0, _) => (-60.0 * (t - 0.3 - 0.4 * k as f64).powi(2)).exp(),
                (1, _) => (-20.0 * (t - 0.4 - 0.2 * k as f64).powi(2)).exp(),
                (2, _) => t.powi(k as i32 + 1),
                _ => (TAU * (k as f64 + 1.5) * t + s).sin(),
            };
            let fpca = fdata_to_pc(&curves(15, &t, 2, c, f), 2, &t).unwrap();
            let v = varimax_fpca(&fpca, 2).unwrap();
            check_invariants(&fpca, &v, 2);
            let (x, y) = (fpca.rotation.column(0), fpca.rotation.column(1));
            let rotated = |angle: f64| {
                let (sin, cos) = angle.sin_cos();
                let a = x.iter().zip(y).map(|(x, y)| x * cos + y * sin).collect();
                let b = x.iter().zip(y).map(|(x, y)| y * cos - x * sin).collect();
                criterion(&[a, b], &fpca.weights)
            };
            let steps = 20_000;
            let best = (0..steps)
                .map(|i| rotated(FRAC_PI_2 * f64::from(i) / f64::from(steps)))
                .fold(f64::NEG_INFINITY, f64::max);
            let ours = criterion(&columns(&v.fpca.rotation, 2), &fpca.weights);
            // The search misses the maximum by at most half a step.
            assert!(ours >= best - 1e-12 * best, "{seed}: {ours} {best}");
            assert!(ours <= best + 1e-6 * best, "{seed}: {ours} {best}");
        }
    }
}

/// Four maxima in a full turn: they are the same pair with other signs and in the other order, so the result does not
/// depend on the pair the rotation starts from. `FpcaResult` is built by turning the components of a fit.
#[test]
fn the_result_does_not_depend_on_the_start() {
    let t = uneven(90);
    let x = curves(12, &t, 5, coefficient, five_functions);
    let fpca = fdata_to_pc(&x, 2, &t).unwrap();
    let expected = varimax_fpca(&fpca, 2).unwrap();
    for step in 0..24 {
        let (sin, cos) = (TAU * f64::from(step) / 24.0 + 0.01).sin_cos();
        let mut turned = fpca.clone();
        for x in [&mut turned.rotation, &mut turned.scores] {
            for i in 0..x.nrows() {
                let (u, v) = (x[(i, 0)], x[(i, 1)]);
                x[(i, 0)] = cos * u + sin * v;
                x[(i, 1)] = cos * v - sin * u;
            }
        }
        let v = varimax_fpca(&turned, 2).unwrap();
        for (a, b) in [
            (&v.fpca.rotation, &expected.fpca.rotation),
            (&v.fpca.scores, &expected.fpca.scores),
        ] {
            for (a, b) in a.as_slice().iter().zip(b.as_slice()) {
                assert!((a - b).abs() < 1e-9, "{step}: {a} {b}");
            }
        }
    }
}

/// The criterion of a sine and a cosine over whole periods is the same for all angles. Without the check the angle
/// would be that of the rounding errors.
#[test]
fn a_flat_criterion_does_not_rotate() {
    // A period of 1 on an even grid without the end point: the sums of the fourth powers are exact.
    let t: Vec<f64> = (0..64).map(|j| f64::from(j) / 64.0).collect();
    let c = |i: usize, k: usize| [[1.0, 0.0], [-1.0, 0.0], [0.0, 0.5], [0.0, -0.5]][i][k];
    let f = |k: usize, t: f64| {
        if k == 0 {
            (TAU * t).sin()
        } else {
            (TAU * t).cos()
        }
    };
    let mut fpca = fdata_to_pc(&curves(4, &t, 2, c, f), 2, &t).unwrap();
    fpca.weights = vec![1.0 / 64.0; 64];
    for (k, column) in [(0, f), (1, f)] {
        let values: Vec<f64> = t.iter().map(|&t| 2.0_f64.sqrt() * column(k, t)).collect();
        fpca.rotation.column_mut(k).copy_from_slice(&values);
    }
    let v = varimax_fpca(&fpca, 2).unwrap();
    assert!(v.converged);
    for a in 0..2 {
        for b in 0..2 {
            let unit = f64::from(u8::from(a == b));
            assert_eq!(v.rotation_matrix[(a, b)].abs(), unit);
        }
    }
}

/// Coefficients with the same variance: the principal components are arbitrary, the rotated ones are the bumps.
#[test]
fn components_with_equal_variance() {
    let t = grid(101);
    let c = |i: usize, k: usize| {
        let angle = PI * i as f64 / 4.0;
        [angle.sin(), angle.cos()][k]
    };
    let f = |k: usize, t: f64| (-200.0 * (t - 0.25 - 0.5 * k as f64).powi(2)).exp();
    let fpca = fdata_to_pc(&curves(8, &t, 2, c, f), 2, &t).unwrap();
    let v = varimax_fpca(&fpca, 2).unwrap();
    assert!((v.variance[0] / v.variance[1] - 1.0).abs() < 1e-9);
    // Ties are ordered from left to right, and the bumps are positive.
    for k in 0..2 {
        let psi = v.fpca.rotation.column(k);
        assert!(psi[25 + 50 * k] > 1.0);
        assert!(psi[75 - 50 * k].abs() < 1e-6);
    }
}

#[test]
fn components_without_variance_are_not_rotated() {
    let t = uneven(60);
    // Rank 3 with 12 curves, in small and large units and on a high level.
    for (unit, level) in [(1.0, 0.0), (1e-9, 0.0), (1e9, 0.0), (1.0, 1e6)] {
        let mut x = curves(12, &t, 3, coefficient, five_functions);
        x.as_mut_slice()
            .iter_mut()
            .for_each(|v| *v = level + unit * *v);
        let three = varimax_fpca(&fdata_to_pc(&x, 3, &t).unwrap(), 3).unwrap();
        let fpca = fdata_to_pc(&x, 12, &t).unwrap();
        for k in [4, 12] {
            let v = varimax_fpca(&fpca, k).unwrap();
            assert_eq!(v.n_rotated, 3, "{unit} {level}");
            check_invariants(&fpca, &v, k);
            for c in 0..3 {
                for (a, b) in v
                    .fpca
                    .rotation
                    .column(c)
                    .iter()
                    .zip(three.fpca.rotation.column(c))
                {
                    assert!((a - b).abs() < 1e-7);
                }
            }
        }
    }
    // Constant curves have no component with variance.
    let x = FdMatrix::from_column_major(vec![3.7; 5 * 60], 5, 60).unwrap();
    let fpca = fdata_to_pc(&x, 3, &t).unwrap();
    let v = varimax_fpca(&fpca, 3).unwrap();
    assert_eq!((v.n_rotated, &v.fpca), (0, &fpca));
}

#[test]
fn one_component_stays_as_it_is() {
    let t = grid(31);
    let fpca = fdata_to_pc(&curves(12, &t, 5, coefficient, five_functions), 4, &t).unwrap();
    let v = varimax_fpca(&fpca, 1).unwrap();
    assert_eq!(v.fpca, fpca);
    assert_eq!(v.rotation_matrix.as_slice(), [1.0]);
    assert_eq!(v.variance.len(), 4);
}

#[test]
fn projection_of_new_curves() {
    let t = uneven(80);
    let x = curves(12, &t, 5, coefficient, five_functions);
    let fpca = fdata_to_pc(&x, 5, &t).unwrap();
    let v = varimax_fpca(&fpca, 3).unwrap();
    let scores = v.project(&x).unwrap();
    for (a, b) in scores.as_slice().iter().zip(v.fpca.scores.as_slice()) {
        assert!((a - b).abs() < 1e-10);
    }
    // New curves: the old scores times R.
    let new = curves(4, &t, 5, |i, k| coefficient(i + 20, k), five_functions);
    let old = fpca.project(&new).unwrap();
    let scores = v.project_with_argvals(&new, &t).unwrap();
    for i in 0..4 {
        for c in 0..3 {
            let sum: f64 = (0..3)
                .map(|a| old[(i, a)] * v.rotation_matrix[(a, c)])
                .sum();
            assert!((sum - scores[(i, c)]).abs() < 1e-10);
        }
        assert_eq!(old[(i, 4)], scores[(i, 4)]);
    }
}

#[test]
fn invalid_input_is_an_error() {
    let t = grid(31);
    let fpca = fdata_to_pc(&curves(12, &t, 5, coefficient, five_functions), 3, &t).unwrap();
    for k in [0, 4] {
        let r = varimax_fpca(&fpca, k);
        assert!(matches!(r, Err(FdarError::InvalidParameter { .. })));
    }
    let mut bad = fpca.clone();
    bad.rotation[(3, 1)] = f64::NAN;
    assert!(matches!(
        varimax_fpca(&bad, 2),
        Err(FdarError::InvalidParameter { .. })
    ));
    let mut bad = fpca;
    bad.weights.pop();
    assert!(matches!(
        varimax_fpca(&bad, 2),
        Err(FdarError::InvalidDimension { .. })
    ));
}

/// With more than two components no small rotation improves the criterion.
#[test]
fn the_result_is_a_maximum_for_more_components() {
    let t = uneven(101);
    let fpca = fdata_to_pc(&curves(12, &t, 5, coefficient, five_functions), 5, &t).unwrap();
    for k in 3..=5 {
        let v = varimax_fpca(&fpca, k).unwrap();
        let psi = columns(&v.fpca.rotation, k);
        let best = criterion(&psi, &fpca.weights);
        assert!(best > criterion(&columns(&fpca.rotation, k), &fpca.weights));
        // `criterion` of the result is the first term of the criterion times the length 1 of the domain; the second
        // one is 1 for each component.
        assert!((v.criterion - k as f64 - best).abs() < 1e-9 * best);
        for a in 0..k {
            for b in 0..k {
                for angle in [1e-4_f64, 0.01, 0.3, 0.7] {
                    if a != b {
                        let (sin, cos) = angle.sin_cos();
                        let mut turned = psi.clone();
                        for j in 0..t.len() {
                            turned[a][j] = cos * psi[a][j] + sin * psi[b][j];
                            turned[b][j] = cos * psi[b][j] - sin * psi[a][j];
                        }
                        assert!(
                            criterion(&turned, &fpca.weights) < best,
                            "{k} {a} {b} {angle}"
                        );
                    }
                }
            }
        }
    }
}
