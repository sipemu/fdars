//! Conformal prediction sets with naive Bayes, and the reason why there are none with support vectors (GH #175).

use fdars_core::conformal::{
    conformal_classif, conformal_classif_with_argvals, ClassificationScore,
    ConformalClassificationResult,
};
use fdars_core::matrix::FdMatrix;
use fdars_core::FdarError;

/// Constant curves on 4 points. Their only component is the level.
fn levels(values: &[f64]) -> FdMatrix {
    FdMatrix::from_column_major(values.repeat(4), values.len(), 4).unwrap()
}

fn naive_bayes(
    x: &[f64],
    y: &[usize],
    new: &[f64],
    score: ClassificationScore,
    alpha: f64,
    seed: u64,
) -> ConformalClassificationResult {
    let (x, new) = (levels(x), levels(new));
    conformal_classif(
        &x,
        y,
        &new,
        None,
        None,
        1,
        "naive_bayes",
        0,
        score,
        0.3,
        alpha,
        seed,
    )
    .unwrap()
}

/// Probability of class 1 at `v`: normal densities with the means and variances of the classes, times their shares.
fn probability(x: &[f64], y: &[usize], without: &[usize], v: f64) -> f64 {
    let part = |class: usize| {
        let of_class: Vec<f64> = (0..x.len())
            .filter(|i| !without.contains(i) && y[*i] == class)
            .map(|i| x[i])
            .collect();
        let n = of_class.len() as f64;
        let mean = of_class.iter().sum::<f64>() / n;
        let var = of_class.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
        n * (-(v - mean).powi(2) / (2.0 * var)).exp() / var.sqrt()
    };
    part(1) / (part(0) + part(1))
}

/// The split is random, so all 120 choices of 3 calibration curves of 10 are tried. Exactly one gives these scores, and
/// the sets for new curves follow from it.
#[test]
fn sets_follow_from_the_definition() {
    let x = [0.3, 1.1, 1.9, 0.2, 2.6, 1.7, 2.2, 3.4, 4.1, 3.0];
    let y = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1];
    let new = [-1.0, 1.0, 1.8, 2.1, 2.4, 3.0, 6.0];
    for seed in 1..5 {
        let r = naive_bayes(&x, &y, &new, ClassificationScore::Lac, 0.3, seed);
        let score = |split: &[usize], i: usize| {
            let p = probability(&x, &y, split, x[i]);
            if y[i] == 1 {
                1.0 - p
            } else {
                p
            }
        };
        let mut found = Vec::new();
        for a in 0..10 {
            for b in a + 1..10 {
                for c in b + 1..10 {
                    let split = [a, b, c];
                    let mut expected = split.map(|i| score(&split, i));
                    expected.sort_by(f64::total_cmp);
                    let mut got = r.calibration_scores.clone();
                    got.sort_by(f64::total_cmp);
                    if expected.iter().zip(&got).all(|(e, g)| (e - g).abs() < 1e-9) {
                        found.push((split, expected));
                    }
                }
            }
        }
        assert_eq!(found.len(), 1, "{seed}");
        let (split, scores) = &found[0];
        // Rank ceil(4 * 0.7) = 3.
        for (v, set) in new.iter().zip(&r.prediction_sets) {
            let p = probability(&x, &y, split, *v);
            let expected: Vec<usize> = [p, 1.0 - p]
                .iter()
                .enumerate()
                .filter(|(_, s)| **s <= scores[2])
                .map(|(class, _)| class)
                .collect();
            let mut set = set.clone();
            set.sort_unstable();
            assert_eq!(set, expected, "{seed} {v}");
        }
    }
}

/// 200 data sets of 40 curves with 20 new ones each: the share of sets that hold the true class.
#[test]
fn sets_hold_the_true_class_often_enough() {
    let mut state = 7_u64;
    let mut uniform = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1_u64 << 53) as f64
    };
    // Triangular distributions, not normal ones: the coverage does not need the right densities.
    let mut draw = |n: usize| -> (Vec<f64>, Vec<usize>) {
        (0..n)
            .map(|i| (uniform() + uniform() + 0.7 * (i % 3) as f64, i % 3))
            .unzip()
    };
    for (score, at_most) in [
        (ClassificationScore::Lac, 0.9),
        (ClassificationScore::Aps, 1.0),
    ] {
        let mut hits = 0;
        for seed in 0..200 {
            let (x, y) = draw(40);
            let (new, truth) = draw(20);
            let r = naive_bayes(&x, &y, &new, score, 0.2, seed);
            let sets = r.prediction_sets.iter().zip(&truth);
            hits += sets.filter(|(set, class)| set.contains(class)).count();
        }
        let coverage = hits as f64 / 4000.0;
        // The rank ceil(13 * 0.8) = 11 of 12 calibration curves gives 11/13 = 0.85 on average for LAC.
        // The scores of APS have no random part, so its sets are larger than needed with every classifier.
        assert!(coverage > 0.8 && coverage <= at_most, "{coverage}");
    }
}

#[test]
fn support_vector_machine_is_refused_with_the_reason() {
    let x = levels(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    let y = [0, 0, 0, 0, 1, 1, 1, 1];
    let t = [0.0, 1.0, 2.0, 3.0];
    let lac = ClassificationScore::Lac;
    let run = |method: &str| {
        [
            conformal_classif(&x, &y, &x, None, None, 1, method, 3, lac, 0.3, 0.2, 1),
            conformal_classif_with_argvals(
                &x, &y, &t, &x, None, None, 1, method, 3, lac, 0.3, 0.2, 1,
            ),
        ]
    };
    for (method, reason) in [("svm", "no class probabilities"), ("tree", "'naive_bayes'")] {
        for r in run(method) {
            let Err(FdarError::InvalidParameter { parameter, message }) = r else {
                panic!("{method}: {r:?}");
            };
            assert_eq!(parameter, "classifier");
            assert!(message.contains(reason), "{message}");
        }
    }
    assert!(run("naive_bayes").iter().all(Result::is_ok));
}
