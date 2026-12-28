//! `two_sample_mean_test` against Hotelling's two-sample test in R (GH #175).

use fdars_core::inference::two_sample_mean_test;
use fdars_core::matrix::FdMatrix;
use fdars_core::FdarError;

const T: [f64; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];

fn rows(values: &[[f64; 5]]) -> FdMatrix {
    let columns = (0..5).flat_map(|j| values.iter().map(move |r| r[j]));
    FdMatrix::from_column_major(columns.collect(), values.len(), 5).unwrap()
}

fn groups() -> (FdMatrix, FdMatrix) {
    let a = [
        [0.1, 1.2, 0.3, -0.8, 0.2],
        [-0.3, 0.7, 0.1, -1.1, 0.4],
        [0.5, 1.6, -0.2, -0.4, 0.1],
        [0.0, 0.9, 0.6, -1.3, -0.2],
        [0.2, 1.4, 0.2, -0.9, 0.6],
    ];
    let b = [
        [0.6, 1.5, 0.4, -0.2, 0.7],
        [0.3, 1.1, 0.9, -0.6, 0.3],
        [0.9, 1.3, 0.7, 0.1, 0.5],
        [0.4, 1.9, 0.5, -0.5, 1.0],
        [0.1, 1.0, 1.1, -0.7, 0.8],
        [0.7, 1.7, 0.2, -0.3, 0.4],
    ];
    (rows(&a), rows(&b))
}

/// R 4.6.2, with the curves above in the rows of `a` and `b`:
///
/// ```r
/// x <- rbind(a, b); g <- factor(rep(1:2, c(5, 6))); w <- c(1, 4, 2, 4, 1) / 12
/// s <- svd(scale(x, scale = FALSE) %*% diag(sqrt(w)))
/// z <- s$u[, 1:p] %*% diag(s$d[1:p])              # the scores
/// S <- (4 * cov(z[g == 1, ]) + 5 * cov(z[g == 2, ])) / 9
/// d <- colMeans(z[g == 1, ]) - colMeans(z[g == 2, ])
/// T2 <- 30 / 11 * t(d) %*% solve(S, d)
/// pf((10 - p) / (9 * p) * T2, p, 10 - p, lower.tail = FALSE)
/// ```
///
/// `summary(manova(z ~ g), test = "Hotelling")` gives the same p-values, and so does `t.test` with `var.equal = TRUE`
/// for one component.
#[test]
fn mean_test_is_hotellings_test_of_the_scores() {
    let (a, b) = groups();
    let reference = [
        (5.27164230421333, 0.0473075560764042),
        (32.479279867215, 0.00221638502013289),
        (53.8487263173748, 0.00243864067264451),
        (54.0200730517339, 0.0104027794135376),
    ];
    for (p, (statistic, p_value)) in (1..).zip(reference) {
        let r = two_sample_mean_test(&a, &b, &T, p).unwrap();
        assert!((r.statistic / statistic - 1.0).abs() < 1e-9, "{p} {r:?}");
        assert!((r.p_value / p_value - 1.0).abs() < 1e-9, "{p} {r:?}");
        assert_eq!(r.n_perm, 0);
    }
}

/// The variance contained the difference of the means, so the p-value of 2 + 2 curves was never below 0.22.
#[test]
fn a_huge_difference_is_significant_with_few_curves() {
    let (a, b) = groups();
    let shifted = |c: f64| {
        let mut b = b.clone();
        b.as_mut_slice().iter_mut().for_each(|v| *v += c);
        b
    };
    for p in 1..=4 {
        assert!(
            two_sample_mean_test(&a, &shifted(1e4), &T, p)
                .unwrap()
                .p_value
                < 1e-9
        );
    }
    let two = |x: &FdMatrix| x.select_rows(&[0, 1]);
    let r = two_sample_mean_test(&two(&a), &two(&shifted(1e4)), &T, 2).unwrap();
    assert!(r.p_value < 1e-3, "{r:?}");
}

/// Hotelling's statistic needs more curves than components.
#[test]
fn too_many_components_for_the_curves_are_an_error() {
    let (a, b) = groups();
    let two = |x: &FdMatrix| x.select_rows(&[0, 1]);
    let r = two_sample_mean_test(&two(&a), &two(&b), &T, 3);
    assert!(
        matches!(r, Err(FdarError::InvalidParameter { .. })),
        "{r:?}"
    );
}

#[test]
fn curves_without_variance_within_the_groups() {
    let constant = |n: usize, c: f64| FdMatrix::from_column_major(vec![c; 5 * n], n, 5).unwrap();
    for c in [0.0, 1.0, 1e9] {
        let r = two_sample_mean_test(&constant(3, c), &constant(4, c), &T, 2).unwrap();
        assert_eq!((r.statistic, r.p_value), (0.0, 1.0));
    }
    // All curves of a group are the same, and the groups differ.
    let r = two_sample_mean_test(&constant(3, 0.0), &constant(4, 1.0), &T, 2).unwrap();
    assert!(r.statistic > 1e6 && r.p_value < 1e-6, "{r:?}");
}
