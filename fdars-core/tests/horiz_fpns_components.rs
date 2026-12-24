//! Components of `horiz_fpns` (GH #141): orthogonal, removed completely, in the scale of
//! `horiz_fpca`.

use fdars_core::alignment::{horiz_fpns, FpnsResult, KarcherMeanResult};
use fdars_core::elastic_fpca::horiz_fpca;
use fdars_core::matrix::FdMatrix;
use fdars_core::warping::exp_map_sphere;
use std::f64::consts::{PI, SQRT_2};

fn even(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1) as f64).collect()
}

fn grids() -> Vec<(&'static str, Vec<f64>)> {
    let gap = |m: usize| even(m + 6).into_iter().enumerate();
    vec![
        ("even 31", even(31)),
        ("even 101", even(101)),
        ("shifted", even(61).iter().map(|t| 10.0 + 4.0 * t).collect()),
        ("square", even(81).iter().map(|t| t * t).collect()),
        (
            "gap",
            gap(75)
                .filter(|(j, _)| !(30..36).contains(j))
                .map(|(_, t)| t)
                .collect(),
        ),
    ]
}

fn unit(argvals: &[f64]) -> Vec<f64> {
    let (start, end) = (argvals[0], argvals[argvals.len() - 1]);
    argvals
        .iter()
        .map(|t| (t - start) / (end - start))
        .collect()
}

/// Cell widths relative to the mean spacing.
fn widths(argvals: &[f64]) -> Vec<f64> {
    let t = unit(argvals);
    let last = t.len() - 1;
    (0..=last)
        .map(|j| {
            let width = match j {
                0 => t[1] - t[0],
                _ if j == last => t[last] - t[last - 1],
                _ => 0.5 * (t[j + 1] - t[j - 1]),
            };
            width * last as f64
        })
        .collect()
}

/// `horiz_fpns` uses only the warps of the alignment result.
fn alignment(gammas: FdMatrix) -> KarcherMeanResult {
    let (n, m) = gammas.shape();
    KarcherMeanResult::new(
        vec![0.0; m],
        vec![0.0; m],
        gammas,
        FdMatrix::zeros(n, m),
        1,
        true,
        None,
    )
}

/// Phase directions of unit L2 length, orthogonal to each other and to the identity (ψ = 1).
fn direction(k: usize, t: f64) -> f64 {
    SQRT_2 * ((k + 1) as f64 * PI * t).cos()
}

/// Warps with `ψ_i = exp_1(Σ_k scores[i][k]·direction_k)`, integrated on a fine grid.
fn warps(argvals: &[f64], scores: &[Vec<f64>]) -> KarcherMeanResult {
    let fine = even(20_001);
    let one = vec![1.0; fine.len()];
    let mut gammas = FdMatrix::zeros(scores.len(), argvals.len());
    let (start, end) = (argvals[0], argvals[argvals.len() - 1]);
    for (i, row) in scores.iter().enumerate() {
        let v: Vec<f64> = fine
            .iter()
            .map(|&t| {
                row.iter()
                    .enumerate()
                    .map(|(k, s)| s * direction(k, t))
                    .sum()
            })
            .collect();
        let psi = exp_map_sphere(&one, &v, &fine);
        assert!(psi.iter().all(|&p| p > 0.0));
        let mut gamma = vec![0.0; fine.len()];
        for j in 1..fine.len() {
            let mean = 0.5 * (psi[j].powi(2) + psi[j - 1].powi(2));
            gamma[j] = gamma[j - 1] + mean * (fine[j] - fine[j - 1]);
        }
        let total = gamma[fine.len() - 1];
        for (j, t) in unit(argvals).into_iter().enumerate() {
            let position = t * (fine.len() - 1) as f64;
            let left = (position as usize).min(fine.len() - 2);
            let share = position - left as f64;
            let g = (gamma[left] + share * (gamma[left + 1] - gamma[left])) / total;
            gammas[(i, j)] = start + g * (end - start);
        }
    }
    alignment(gammas)
}

/// 12 curves with four correlated phase directions; the scores do not sum to 0.
fn mixed_scores() -> Vec<Vec<f64>> {
    (0..12)
        .map(|i| {
            let u = |a: f64| (a * (f64::from(i) + 0.7)).sin();
            let first = 0.25 * u(1.7) + 0.05;
            vec![
                first,
                0.12 * u(2.9) + 0.2 * first,
                0.07 * u(4.3),
                0.03 * u(0.9),
            ]
        })
        .collect()
}

fn dot(w: &[f64], a: &[f64], b: &[f64]) -> f64 {
    w.iter().zip(a).zip(b).map(|((w, a), b)| w * a * b).sum()
}

fn fpns(alignment: &KarcherMeanResult, argvals: &[f64], ncomp: usize) -> FpnsResult {
    horiz_fpns(alignment, argvals, ncomp).unwrap()
}

#[test]
fn components_are_orthonormal() {
    for (name, t) in grids() {
        let result = fpns(&warps(&t, &mixed_scores()), &t, 4);
        let w = widths(&t);
        for a in 0..4 {
            for b in 0..4 {
                let product = dot(&w, &result.components.row(a), &result.components.row(b));
                let expected = f64::from(u8::from(a == b));
                assert!(
                    (product - expected).abs() < 1e-7,
                    "{name}: component {a} times {b} is {product}"
                );
            }
        }
    }
}

/// Subtracting the scores times the components leaves nothing along them, and each score is what
/// the first shooting vectors have along the component.
#[test]
fn no_variance_is_left_along_a_removed_component() {
    for (name, t) in grids() {
        let data = warps(&t, &mixed_scores());
        let result = fpns(&data, &t, 4);
        let shooting = horiz_fpca(&data, &t, 1).unwrap().shooting_vectors;
        let w = widths(&t);
        let mut rest = 0.0;
        let mut total = 0.0;
        for i in 0..shooting.nrows() {
            let mut v = shooting.row(i);
            total += dot(&w, &v, &v);
            for k in 0..4 {
                let component = result.components.row(k);
                let score = dot(&w, &v, &component);
                assert!(
                    (score - result.scores[(i, k)]).abs() < 1e-6,
                    "{name}: curve {i} component {k}: {score} vs {}",
                    result.scores[(i, k)]
                );
                v.iter_mut()
                    .zip(&component)
                    .for_each(|(v, c)| *v -= score * c);
                for earlier in 0..=k {
                    let left = dot(&w, &v, &result.components.row(earlier));
                    assert!(left.abs() < 1e-6, "{name}: {left} left along {earlier}");
                }
            }
            rest += dot(&w, &v, &v);
        }
        // Four directions are in the data; the exponential map is undone by the shooting vectors.
        assert!(rest < 1e-4 * total, "{name}: {rest} of {total} is left");
    }
}

#[test]
fn known_phase_directions_are_found() {
    // Zero sums and uncorrelated: the mean is the identity, the directions are the components.
    // The first curve has only the first direction, the last curve none.
    let scores: Vec<Vec<f64>> = [
        [0.3, 0.0, 0.0],
        [-0.3, 0.0, 0.0],
        [0.0, 0.15, 0.0],
        [0.0, -0.15, 0.0],
        [0.0, 0.0, 0.05],
        [0.0, 0.0, -0.05],
        [0.0, 0.0, 0.0],
    ]
    .iter()
    .map(|s| s.to_vec())
    .collect();
    let t = even(201);
    let result = fpns(&warps(&t, &scores), &t, 3);
    let scale = (t.len() as f64 - 1.0).sqrt();
    for k in 0..3 {
        let component = result.components.row(k);
        let sign = component[0].signum();
        let error = (component.iter().zip(&t))
            .map(|(c, &t)| (sign * c * scale - direction(k, t)).abs())
            .fold(0.0, f64::max);
        assert!(error < 0.03, "component {k} is off by {error}");
        for (i, row) in scores.iter().enumerate() {
            let score = sign * result.scores[(i, k)] / scale;
            assert!(
                (score - row[k]).abs() < 2e-3,
                "curve {i} component {k}: {score} vs {}",
                row[k]
            );
        }
    }
    for (k, a) in [0.3_f64, 0.15, 0.05].iter().enumerate() {
        let variance = result.explained_variance[k] / 200.0;
        let expected = 2.0 * a * a / 6.0;
        assert!(
            (variance / expected - 1.0).abs() < 0.02,
            "variance {k}: {variance} vs {expected}"
        );
    }
}

#[test]
fn variances_do_not_increase() {
    for (name, t) in grids() {
        let variances = fpns(&warps(&t, &mixed_scores()), &t, 6).explained_variance;
        for pair in variances.windows(2) {
            assert!(
                pair[1] <= pair[0] * (1.0 + 1e-6) + 1e-12 * variances[0],
                "{name}: {variances:?}"
            );
        }
    }
}

/// The first removal does not move the mean, so the components are those of `horiz_fpca`.
#[test]
fn same_result_as_horizontal_fpca() {
    for (name, t) in grids() {
        let data = warps(&t, &mixed_scores());
        let result = fpns(&data, &t, 4);
        let fpca = horiz_fpca(&data, &t, 4).unwrap();
        let w = widths(&t);
        for k in 0..4 {
            let component = result.components.row(k);
            let cosine = dot(&w, &component, &fpca.eigenfunctions_psi.row(k));
            assert!(cosine.abs() > 1.0 - 1e-6, "{name}: component {k}: {cosine}");
            let ratio = result.explained_variance[k] / fpca.eigenvalues[k];
            assert!((ratio - 1.0).abs() < 1e-5, "{name}: variance {k}: {ratio}");
            let shift = result.subsphere_means[k]
                .iter()
                .zip(&result.subsphere_means[0])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(shift < 1e-6, "{name}: mean {k} moved by {shift}");
        }
    }
}

/// A first curve that equals the mean gives no start for the power iteration.
#[test]
fn first_curve_at_the_mean() {
    let t = even(101);
    let mut scores = vec![vec![0.0, 0.0]];
    for (a, b) in [(0.2, 0.0), (-0.2, 0.0), (0.0, 0.1), (0.0, -0.1)] {
        scores.push(vec![a, b]);
    }
    let result = fpns(&warps(&t, &scores), &t, 2);
    let expected = [0.02, 0.005].map(|v| v * 100.0);
    for (variance, expected) in result.explained_variance.iter().zip(expected) {
        assert!(
            (variance / expected - 1.0).abs() < 0.02,
            "{variance} vs {expected}"
        );
    }
}
