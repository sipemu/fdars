//! Weights of the wavelet coefficients in `wcr` (GH #148).

use fdars_core::matrix::FdMatrix;
use fdars_core::wavelet::regression::{wcr, WcrConfig, WcrMethod, WcrResult, WcrWeighting};
use fdars_core::wavelet::{BoundaryMode, WaveletFamily};

/// Values in [-1, 1] without a pattern.
fn noise(i: usize, k: usize) -> f64 {
    let v = ((i * 131 + k * 7919 + 17) as f64 * 12.9898).sin() * 43758.5453;
    2.0 * (v - v.floor()) - 1.0
}

const N: usize = 60;
/// A power of 2: the periodic transform is orthonormal.
const M: usize = 64;

/// Curves from 12 sine functions with decreasing variance, and a response with known β.
fn data() -> (FdMatrix, Vec<f64>) {
    let mut x = FdMatrix::zeros(N, M);
    let mut y = vec![0.0; N];
    for i in 0..N {
        for j in 0..M {
            let t = j as f64 / (M - 1) as f64;
            x[(i, j)] = (1..=12)
                .map(|k| noise(i, k) / k as f64 * (3.0 * k as f64 * t + k as f64).sin())
                .sum();
            y[i] += x[(i, j)] * ((3.0 * t).sin() + t) / M as f64;
        }
        y[i] += 0.02 * noise(i, 99);
    }
    (x, y)
}

fn fit(
    method: WcrMethod,
    weighting: WcrWeighting,
    ncomp: usize,
    family: WaveletFamily,
) -> WcrResult {
    let (x, y) = data();
    let mut config = WcrConfig::default();
    config.method = method;
    config.weighting = weighting;
    config.ncomp = ncomp;
    config.family = family;
    wcr(&x, &y, &config).unwrap()
}

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn centered(v: &[f64]) -> Vec<f64> {
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    v.iter().map(|v| v - mean).collect()
}

/// `K v` for the Gram matrix of the centered curves, with no weights and no wavelets.
fn gram_times(x: &FdMatrix, v: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; N];
    for j in 0..M {
        let column = centered(x.column(j));
        let s = dot(&column, v);
        out.iter_mut().zip(&column).for_each(|(o, c)| *o += c * s);
    }
    out
}

/// Mean of y plus the projection of y on orthonormal vectors that are added one by one.
struct Projection {
    basis: Vec<Vec<f64>>,
}

impl Projection {
    /// Add `v` without its part in the space so far; returns the new unit vector.
    fn add(&mut self, mut v: Vec<f64>) -> Vec<f64> {
        for _ in 0..2 {
            for b in &self.basis {
                let c = dot(&v, b);
                v.iter_mut().zip(b).for_each(|(v, b)| *v -= c * b);
            }
        }
        let norm = dot(&v, &v).sqrt();
        v.iter_mut().for_each(|v| *v /= norm);
        self.basis.push(v.clone());
        v
    }

    fn fitted(&self) -> Vec<f64> {
        let (_, y) = data();
        let mut out = vec![y.iter().sum::<f64>() / N as f64; N];
        for b in &self.basis {
            let c = dot(&y, b);
            out.iter_mut().zip(b).for_each(|(o, b)| *o += c * b);
        }
        out
    }
}

/// PLS with k components is least squares on the Krylov space K y, K² y, ... of the curves.
#[test]
fn equal_weights_give_the_pls_of_the_curves() {
    let mut reference = Projection { basis: vec![] };
    let (x, y) = data();
    let mut v = centered(&y);
    for ncomp in 1..=4 {
        v = reference.add(gram_times(&x, &v));
        for family in [WaveletFamily::Haar, WaveletFamily::Daubechies(4)] {
            let fit = fit(WcrMethod::Pls, WcrWeighting::Equal, ncomp, family);
            let error = largest_difference(&fit.fitted_values, &reference.fitted());
            assert!(error < 1e-9, "{ncomp} components: {error}");
        }
    }
}

/// PCR with k components is least squares on the first k eigenvectors of K.
#[test]
fn equal_weights_give_the_pcr_of_the_curves() {
    let (x, _) = data();
    let mut reference = Projection { basis: vec![] };
    for ncomp in 1..=3 {
        // Power iteration in the space without the eigenvectors found before.
        let mut v: Vec<f64> = (0..N).map(|i| noise(i, 500 + ncomp)).collect();
        for _ in 0..3000 {
            v = reference.add(gram_times(&x, &v));
            reference.basis.pop();
        }
        reference.add(v);
        for family in [WaveletFamily::Haar, WaveletFamily::Daubechies(4)] {
            let fit = fit(WcrMethod::Pcr, WcrWeighting::Equal, ncomp, family);
            let error = largest_difference(&fit.fitted_values, &reference.fitted());
            assert!(error < 1e-9, "{ncomp} components: {error}");
        }
    }
}

#[test]
fn simpson_weights_stay_the_default() {
    assert_eq!(WcrConfig::default().weighting, WcrWeighting::Simpson);
    let (x, y) = data();
    for method in [WcrMethod::Pcr, WcrMethod::Pls] {
        let mut config = WcrConfig::default();
        config.method = method;
        config.ncomp = 2;
        let default = wcr(&x, &y, &config).unwrap();
        let family = WaveletFamily::Daubechies(4);
        assert_eq!(
            default,
            fit(method, WcrWeighting::Simpson, 2, family.clone())
        );
        let equal = fit(method, WcrWeighting::Equal, 2, family);
        assert!(largest_difference(&default.fitted_values, &equal.fitted_values) > 1e-6);
    }
}

#[test]
fn equal_weights_predict_the_fitted_values_and_keep_beta_consistent() {
    let (x, y) = data();
    for method in [WcrMethod::Pcr, WcrMethod::Pls] {
        for mode in [BoundaryMode::Periodic, BoundaryMode::Symmetric] {
            let mut config = WcrConfig::default();
            config.method = method;
            config.mode = mode;
            config.ncomp = 3;
            config.weighting = WcrWeighting::Equal;
            let fit = wcr(&x, &y, &config).unwrap();
            let predicted = fit.predict(&x).unwrap();
            assert!(largest_difference(&predicted, &fit.fitted_values) < 1e-8);
            let from_beta: Vec<f64> = (0..N)
                .map(|i| fit.intercept + dot(&x.row(i), &fit.beta_t))
                .collect();
            assert!(largest_difference(&from_beta, &fit.fitted_values) < 1e-8);
        }
    }
}

/// With as many components as the curves have, both are the least-squares fit.
#[test]
fn weights_do_not_matter_with_all_components() {
    for method in [WcrMethod::Pcr, WcrMethod::Pls] {
        let family = WaveletFamily::Daubechies(4);
        let a = fit(method, WcrWeighting::Simpson, 12, family.clone());
        let b = fit(method, WcrWeighting::Equal, 12, family);
        assert!(largest_difference(&a.fitted_values, &b.fitted_values) < 1e-7);
    }
}

#[cfg(feature = "serde")]
#[test]
fn stored_configurations_without_the_field_still_load() {
    let mut value = serde_json::to_value(WcrConfig::default()).unwrap();
    value.as_object_mut().unwrap().remove("weighting").unwrap();
    let config: WcrConfig = serde_json::from_value(value).unwrap();
    assert_eq!(config, WcrConfig::default());
}
