//! Standard errors of β(t) with the covariances of the coefficients, against R (GH #176).

use fdars_core::matrix::FdMatrix;
use fdars_core::scalar_on_function::{
    fregre_lm_with_argvals, functional_glm_with_argvals, functional_logistic_with_argvals,
    GlmFamily,
};

const N: usize = 40;

struct Example {
    a: Vec<f64>,
    b: Vec<f64>,
    z: FdMatrix,
    noise: Vec<f64>,
    curves: FdMatrix,
    t: Vec<f64>,
}

/// Curves `a + b t` at 5 points. The covariate is correlated with both coefficients.
///
/// The reference values are from R 4.6.2: `i <- 0:39; a <- sin(1.3*i); b <- 2*cos(2.1*i); z <- a - b + 0.5*sin(3.7*i);
/// e <- sin(17*i + 1)`, `V <- vcov(fit)[2:3, 2:3]` for a fit of `y ~ a + b + z` with `lm` or `glm`. The integral of
/// `β(t) (a + b t)` is `a c1 + b c2` for `β(t) = (1, t) G^-1 c` with the Gram matrix G of 1 and t, so the standard
/// errors are the roots of the diagonal of `(1, t) G^-1 V G^-1 (1, t)'`. They do not use principal components.
fn example() -> Example {
    let f = |g: &dyn Fn(f64) -> f64| (0..N).map(|i| g(i as f64)).collect::<Vec<f64>>();
    let a = f(&|i| (1.3 * i).sin());
    let b = f(&|i| 2.0 * (2.1 * i).cos());
    let z = (0..N).map(|i| a[i] - b[i] + 0.5 * (3.7 * i as f64).sin());
    let z = FdMatrix::from_column_major(z.collect(), N, 1).unwrap();
    let t = vec![0.0, 0.25, 0.5, 0.75, 1.0];
    let mut curves = FdMatrix::zeros(N, t.len());
    for i in 0..N {
        for (j, t) in t.iter().enumerate() {
            curves[(i, j)] = a[i] + b[i] * t;
        }
    }
    let noise = f(&|i| (17.0 * i + 1.0).sin());
    Example {
        a,
        b,
        z,
        noise,
        curves,
        t,
    }
}

impl Example {
    fn response(&self, g: impl Fn(f64, f64, f64, f64) -> f64) -> Vec<f64> {
        (0..N)
            .map(|i| g(self.a[i], self.b[i], self.z[(i, 0)], self.noise[i]))
            .collect()
    }

    fn numbers(&self) -> Vec<f64> {
        self.response(|a, b, z, e| a + 0.5 * b + 0.3 * z + e)
    }

    fn classes(&self) -> Vec<f64> {
        self.response(|a, b, _, e| f64::from(u8::from(0.7 * a + 0.4 * b + 2.0 * e > 0.0)))
    }
}

fn assert_relative(got: &[f64], reference: &[f64], what: &str) {
    assert_eq!(got.len(), reference.len());
    for (g, r) in got.iter().zip(reference) {
        assert!(
            (g / r - 1.0).abs() < 1e-6,
            "{what}: {got:?} instead of {reference:?}"
        );
    }
}

const LM_WITH_COVARIATE: [f64; 5] = [
    3.4582045302,
    1.9089843904,
    0.3750620778,
    1.2035485247,
    2.7509623535,
];
const BINOMIAL_WITH_COVARIATE: [f64; 5] = [
    9.6852286583,
    5.3428772286,
    1.0451115873,
    3.3825164617,
    7.7197030533,
];

#[test]
fn linear_model_as_in_r() {
    let ex = example();
    let y = ex.numbers();
    let fit = |z| fregre_lm_with_argvals(&ex.curves, &y, &ex.t, z, 2).unwrap();
    let without = [
        0.8325581254,
        0.4862689607,
        0.1670712761,
        0.2598441064,
        0.5960502891,
    ];
    assert_relative(&fit(None).beta_se, &without, "without covariate");
    assert_relative(
        &fit(Some(&ex.z)).beta_se,
        &LM_WITH_COVARIATE,
        "with covariate",
    );
}

#[test]
fn logistic_model_as_in_r() {
    let ex = example();
    let y = ex.classes();
    let fit =
        |z| functional_logistic_with_argvals(&ex.curves, &y, &ex.t, z, 2, 100, 1e-10).unwrap();
    // Without a covariate the weights of the curves already make the coefficients correlated.
    let without = [
        2.3239625653,
        1.3558356512,
        0.4692561778,
        0.7392801544,
        1.6784789758,
    ];
    assert_relative(&fit(None).beta_se, &without, "without covariate");
    assert_relative(
        &fit(Some(&ex.z)).beta_se,
        &BINOMIAL_WITH_COVARIATE,
        "with covariate",
    );
}

#[test]
fn generalized_linear_models_as_in_r() {
    let ex = example();
    let counts = ex.response(|a, b, _, e| (0.8 + 0.3 * a + 0.2 * b + 0.5 * e).exp().floor());
    let positive = ex.response(|a, b, _, e| 1.0 / (2.0 + 0.4 * a + 0.2 * b + 0.8 * e));
    let poisson = [
        3.2864233748,
        1.8114944733,
        0.3516526255,
        1.1519638125,
        2.6251848308,
    ];
    let gamma = [
        2.5677042558,
        1.4210909376,
        0.2854046592,
        0.8825951764,
        2.0278201918,
    ];
    for (family, y, reference) in [
        (GlmFamily::Gaussian, ex.numbers(), LM_WITH_COVARIATE),
        (GlmFamily::Binomial, ex.classes(), BINOMIAL_WITH_COVARIATE),
        (GlmFamily::Poisson, counts, poisson),
        (GlmFamily::Gamma, positive, gamma),
    ] {
        let z = Some(&ex.z);
        let fit = functional_glm_with_argvals(&ex.curves, &y, &ex.t, family, z, 2, 100, 1e-12);
        assert_relative(&fit.unwrap().beta_se, &reference, &format!("{family:?}"));
    }
}
