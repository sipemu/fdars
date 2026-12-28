//! Clusters of one curve, and labels with unused numbers (GH #128).

use fdars_core::clustering::{
    calinski_harabasz, calinski_harabasz_from_distances, silhouette_score_from_distances_with,
    silhouette_score_with, try_calinski_harabasz, try_calinski_harabasz_from_distances,
    try_silhouette_score, try_silhouette_score_from_distances, SingletonSilhouette,
};
use fdars_core::matrix::FdMatrix;

const VALUES: [f64; 7] = [0.0, 1.0, 2.5, 6.0, 7.0, 12.0, 14.0];

/// Constant curves, whose distances are those of the values.
fn curves() -> FdMatrix {
    FdMatrix::from_column_major(VALUES.repeat(2), 7, 2).unwrap()
}

fn distances() -> FdMatrix {
    let d = (0..49)
        .map(|k| (VALUES[k % 7] - VALUES[k / 7]).abs())
        .collect();
    FdMatrix::from_column_major(d, 7, 7).unwrap()
}

/// The index does not depend on the numbers of the clusters. The value is that of
/// `calinski_harabasz_score` in scikit-learn 1.9.1, for both sets of labels.
#[test]
fn unused_labels_are_not_clusters() {
    let grid = [0.0, 1.0];
    for labels in [[0, 0, 0, 1, 1, 2, 2], [1, 1, 1, 3, 3, 6, 6]] {
        let index = try_calinski_harabasz(&curves(), &grid, &labels).unwrap();
        assert!(
            (index - 59.487394957983184).abs() < 1e-10,
            "{labels:?}: {index}"
        );
        assert_eq!(index, calinski_harabasz(&curves(), &grid, &labels));
    }
}

#[test]
fn unused_labels_are_not_clusters_for_distances() {
    let d = distances();
    let plain = calinski_harabasz_from_distances(&d, &[0, 0, 0, 1, 1, 2, 2]);
    let gaps = try_calinski_harabasz_from_distances(&d, &[1, 1, 1, 3, 3, 6, 6]).unwrap();
    // Squared distances: 1219.5 in total, 14.5 within the clusters, k - 1 = 2, n - k = 4.
    assert!(
        (plain - (1219.5 - 14.5) / 2.0 / (14.5 / 4.0)).abs() < 1e-9,
        "{plain}"
    );
    assert_eq!(gaps, plain);
}

/// A single cluster has the index 0, whatever its number is.
#[test]
fn a_single_cluster_with_another_number() {
    assert_eq!(calinski_harabasz(&curves(), &[0.0, 1.0], &[4; 7]), 0.0);
    assert_eq!(calinski_harabasz_from_distances(&distances(), &[4; 7]), 0.0);
}

/// All values are those of `silhouette_samples` in scikit-learn 1.9.1, which gives 0 to a cluster of one.
#[test]
fn silhouette_of_a_cluster_of_one() {
    let labels = [0, 0, 0, 1, 1, 1, 2];
    let expected = [
        0.79,
        0.8295454545454546,
        0.6571428571428571,
        0.2758620689655172,
        0.4857142857142857,
        -0.6363636363636364,
        0.0,
    ];
    let one = try_silhouette_score(&curves(), &[0.0, 1.0], &labels).unwrap();
    let zero = SingletonSilhouette::Zero;
    let a = silhouette_score_with(&curves(), &[0.0, 1.0], &labels, zero).unwrap();
    let b = silhouette_score_from_distances_with(&distances(), &labels, zero).unwrap();
    for i in 0..7 {
        assert!((a[i] - expected[i]).abs() < 1e-12, "{i}: {}", a[i]);
        assert!((b[i] - expected[i]).abs() < 1e-12, "{i}: {}", b[i]);
    }
    assert_eq!(one[..6], a[..6]);
    assert_eq!(one[6], 1.0);
    assert_eq!(
        try_silhouette_score_from_distances(&distances(), &labels).unwrap()[6],
        1.0
    );
}
