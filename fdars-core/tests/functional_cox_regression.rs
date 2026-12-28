//! `fregre_cox` against `survival::coxph` in R, the definition of the partial likelihood and closed forms (GH #130).

use fdars_core::cv::create_stratified_folds;
use fdars_core::matrix::FdMatrix;
use fdars_core::scalar_on_function::{
    fregre_cox, predict_fregre_cox, predict_fregre_cox_survival, CoxTies, FregreCoxResult,
};
use fdars_core::FdarError;
use rand::prelude::*;
use std::f64::consts::TAU;

const TIES: [CoxTies; 2] = [CoxTies::Efron, CoxTies::Breslow];

/// Curves `a sin(2πt) + b t²` at the points `t`.
fn curves(ab: &[(f64, f64)], t: &[f64]) -> FdMatrix {
    let mut x = FdMatrix::zeros(ab.len(), t.len());
    for (i, (a, b)) in ab.iter().enumerate() {
        for (j, t) in t.iter().enumerate() {
            x[(i, j)] = a * (TAU * t).sin() + b * t * t;
        }
    }
    x
}

fn grid(m: usize) -> Vec<f64> {
    (0..m)
        .map(|j| (j as f64 / (m - 1) as f64).powf(1.3))
        .collect()
}

fn one_column(z: Vec<f64>) -> FdMatrix {
    let n = z.len();
    FdMatrix::from_column_major(z, n, 1).unwrap()
}

struct Example {
    ab: Vec<(f64, f64)>,
    z: Vec<f64>,
    times: Vec<f64>,
    events: Vec<bool>,
}

impl Example {
    fn fit(&self, ncomp: usize, ties: CoxTies) -> FregreCoxResult {
        let t = grid(41);
        let z = one_column(self.z.clone());
        let x = curves(&self.ab, &t);
        fregre_cox(&x, &self.times, &self.events, &t, Some(&z), ncomp, ties).unwrap()
    }
}

/// The data of the R script: `i <- 0:40; a <- sin(1.3*i); b <- 0.5*cos(2.1*i); z <- 10*sin(5.1*i);
/// time <- ceiling(6*exp(-0.8*a + b - 0.05*z + sin(17*i))); status <- sin(7.7*i) > -0.5`.
fn example() -> Example {
    let u: Vec<f64> = (0..41).map(f64::from).collect();
    let ab: Vec<_> = u
        .iter()
        .map(|u| ((1.3 * u).sin(), 0.5 * (2.1 * u).cos()))
        .collect();
    let z: Vec<f64> = u.iter().map(|u| 10.0 * (5.1 * u).sin()).collect();
    let times = (0..41)
        .map(|i| {
            let eta = -0.8 * ab[i].0 + ab[i].1 - 0.05 * z[i] + (17.0 * u[i]).sin();
            (6.0 * eta.exp()).ceil()
        })
        .collect();
    let events = u.iter().map(|u| (7.7 * u).sin() > -0.5).collect();
    Example {
        ab,
        z,
        times,
        events,
    }
}

/// Random data with `levels` different times.
fn random_example(seed: u64, n: usize, levels: f64) -> Example {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut e = Example {
        ab: Vec::new(),
        z: Vec::new(),
        times: Vec::new(),
        events: Vec::new(),
    };
    for _ in 0..n {
        let a = rng.gen_range(-1.0..1.0);
        let time: f64 = rng.gen_range(0.0..1.0) * f64::exp(-a);
        e.ab.push((a, rng.gen_range(-1.0..1.0)));
        e.z.push(f64::from(rng.gen_range(0..3)));
        e.times.push((time * levels).floor());
        e.events.push(rng.gen_bool(0.7));
    }
    e
}

fn assert_close(got: &[f64], expected: &[f64], tol: f64, what: &str) {
    assert_eq!(got.len(), expected.len(), "{what}");
    for (g, e) in got.iter().zip(expected) {
        assert!((g - e).abs() <= tol * (1.0 + e.abs()), "{what}: {g} {e}");
    }
}

/// `∫ f(t) g(t) dt` with the weights of the fit.
fn integral(fit: &FregreCoxResult, f: &[f64], g: impl Fn(f64) -> f64) -> f64 {
    (0..f.len())
        .map(|j| f[j] * g(fit.argvals[j]) * fit.fpca.weights[j])
        .sum()
}

/// Results of survival 3.8.12: `g <- coxph(Surv(time, status) ~ a + b + z, ties = ties)` with `eps = 1e-13`.
struct Reference {
    ties: CoxTies,
    /// Of a, b, z.
    coef: [f64; 3],
    /// Of a, z.
    se: [f64; 2],
    cov_az: f64,
    loglik: [f64; 2],
    /// Likelihood ratio, score, Wald, and their p-values.
    tests: [f64; 3],
    p: [f64; 3],
    /// First, second and last value of `survfit(g, newdata)$cumhaz` for the means of a and b, and z = 0.
    cumhaz: [f64; 3],
    /// `summary(survfit(g, newdata), times = c(0.5, 3, 4.5, 20))$surv` for (a, b, z) = (0.5, 0.2, 3), (-1, 0.3, -4).
    surv: [[f64; 2]; 4],
}

const REFERENCES: [Reference; 2] = [
    Reference {
        ties: CoxTies::Efron,
        coef: [0.955208428737367, -2.00189369614, 0.0592662150553957],
        se: [0.338553604575925, 0.032688172903104],
        cov_az: 8.60440363037952e-05,
        loglik: [-76.0865216775093, -66.7708097376642],
        tests: [18.6314238796903, 17.6783268657277, 15.9181467632454],
        p: [
            0.000325815024757074,
            0.00051241028337419,
            0.00117865340994921,
        ],
        cumhaz: [0.0290958932407709, 0.048931220984918, 18.0169904758679],
        surv: [
            [1.0, 1.0],
            [0.8647556843692487, 0.981428402116521],
            [0.7810848621772802, 0.96862795700946],
            [0.0601838230806705, 0.695890184086068],
        ],
    },
    Reference {
        ties: CoxTies::Breslow,
        coef: [0.936926904250805, -1.93201670867785, 0.058371411663593],
        se: [0.340517457206625, 0.0325788923286102],
        cov_az: 8.63476928800607e-05,
        loglik: [-76.816260126756, -67.9817109030486],
        tests: [17.6690984474148, 16.7207070634034, 15.1389856405557],
        p: [
            0.000514658838984243,
            0.000806635113205725,
            0.00170164682420875,
        ],
        cumhaz: [0.0289387710983629, 0.0491455830331212, 17.1619592032875],
        surv: [
            [1.0, 1.0],
            [0.8654103376677784, 0.980764676967374],
            [0.7873027189441649, 0.96837827796714],
            [0.0684653723026132, 0.697473202950523],
        ],
    },
];

/// The two components span the curves, so that the model is the one in a, b and z.
#[test]
fn cox_agrees_with_coxph() {
    let e = example();
    for r in &REFERENCES {
        let fit = e.fit(2, r.ties);
        let sine = |t: f64| (TAU * t).sin();
        let effects = [
            integral(&fit, &fit.beta_t, sine),
            integral(&fit, &fit.beta_t, |t| t * t),
            fit.gamma[0],
        ];
        assert_close(&effects, &r.coef, 1e-9, "coef");

        // The coefficient of a is u'b with the scores u of the sine.
        let u: Vec<f64> = (0..2)
            .map(|k| integral(&fit, fit.fpca.rotation.column(k), sine))
            .collect();
        let v = &fit.covariance;
        let var_a: f64 = (0..2)
            .flat_map(|k| (0..2).map(move |l| (k, l)))
            .map(|(k, l)| u[k] * v[(k, l)] * u[l])
            .sum();
        assert_close(&[var_a.sqrt(), fit.std_errors[2]], &r.se, 1e-9, "se");
        let cov_az = u[0] * v[(0, 2)] + u[1] * v[(1, 2)];
        assert!((cov_az - r.cov_az).abs() < 1e-11, "{cov_az}");

        let loglik = [fit.log_likelihood_null, fit.log_likelihood];
        assert_close(&loglik, &r.loglik, 1e-11, "loglik");
        let tests = [fit.likelihood_ratio_test, fit.score_test, fit.wald_test];
        assert_close(&tests.map(|t| t.statistic), &r.tests, 1e-9, "tests");
        for (t, p) in tests.iter().zip(&r.p) {
            assert!(t.df == 3 && (t.p_value / p - 1.0).abs() < 1e-8);
        }
        assert_close(&[fit.concordance], &[0.775862068965517], 1e-12, "C");
        assert_eq!((fit.n_events, fit.event_times.len()), (28, 17));
        assert_eq!((fit.event_times[1], fit.event_times[16]), (2.0, 86.0));
        let h = &fit.baseline_cumulative_hazard;
        assert_close(&[h[0], h[1], h[16]], &r.cumhaz, 1e-9, "cumhaz");

        let new = curves(&[(0.5, 0.2), (-1.0, 0.3)], &fit.argvals);
        let z = one_column(vec![3.0, -4.0]);
        let s = predict_fregre_cox_survival(&fit, &new, Some(&z), &[0.5, 3.0, 4.5, 20.0]).unwrap();
        assert_close(s.as_slice(), &r.surv.concat(), 1e-9, "surv");
    }
}

/// Log partial likelihood by its definition, with the sums over the risk sets written out.
fn log_likelihood(times: &[f64], events: &[bool], eta: &[f64], ties: CoxTies) -> f64 {
    let n = times.len();
    let sum = |set: &dyn Fn(usize) -> bool| -> f64 {
        (0..n).filter(|&j| set(j)).map(|j| eta[j].exp()).sum()
    };
    let mut total = 0.0;
    for i in (0..n).filter(|&i| events[i]) {
        let tied = |j: usize| events[j] && times[j] == times[i];
        let share = match ties {
            CoxTies::Breslow => 0.0,
            _ => {
                (0..i).filter(|&j| tied(j)).count() as f64
                    / (0..n).filter(|&j| tied(j)).count() as f64
            }
        };
        total += eta[i] - (sum(&|j| times[j] >= times[i]) - share * sum(&tied)).ln();
    }
    total
}

/// Share of concordant pairs by comparing all of them.
fn concordance(times: &[f64], events: &[bool], eta: &[f64]) -> f64 {
    let (mut concordant, mut comparable) = (0.0, 0.0);
    for i in (0..times.len()).filter(|&i| events[i]) {
        for j in 0..times.len() {
            if times[j] > times[i] || (times[j] == times[i] && !events[j]) {
                comparable += 1.0;
                concordant += if (eta[i] - eta[j]).abs() < 1e-9 {
                    0.5
                } else {
                    f64::from(eta[i] > eta[j])
                };
            }
        }
    }
    concordant / comparable
}

#[test]
fn cox_maximizes_the_partial_likelihood() {
    for seed in 0..12 {
        let e = random_example(seed, 40, [6.0, 1e9][seed as usize % 2]);
        let ties = TIES[seed as usize / 2 % 2];
        let fit = e.fit(2, ties);
        let ll = |eta: &[f64]| log_likelihood(&e.times, &e.events, eta, ties);
        let eta = &fit.linear_predictors;
        assert_close(&[fit.log_likelihood], &[ll(eta)], 1e-11, "maximum");
        assert_close(&[fit.log_likelihood_null], &[ll(&[0.0; 40])], 1e-11, "null");
        // Central differences for each column: first derivative 0, second one the information matrix.
        let columns = [fit.fpca.scores.column(0), fit.fpca.scores.column(1), &e.z];
        let mut information = [[0.0; 3]; 3];
        for (r, a) in columns.iter().enumerate() {
            for (c, b) in columns.iter().enumerate() {
                let at = |s: f64, t: f64| {
                    let moved: Vec<f64> = (0..40)
                        .map(|i| eta[i] + 1e-3 * (s * a[i] + t * b[i]))
                        .collect();
                    ll(&moved)
                };
                let mixed = at(1.0, 1.0) - at(1.0, -1.0) - at(-1.0, 1.0) + at(-1.0, -1.0);
                information[r][c] = -mixed / 4e-6;
                let slope = (at(1.0, 0.0) - at(-1.0, 0.0)) / 2e-3;
                assert!(slope.abs() < 1e-4, "{seed} {slope}");
            }
        }
        for (r, row) in information.iter().enumerate() {
            for c in 0..3 {
                let product: f64 = (0..3).map(|k| row[k] * fit.covariance[(k, c)]).sum();
                assert!((product - f64::from(r == c)).abs() < 1e-3, "{seed}");
            }
        }
        let c = concordance(&e.times, &e.events, eta);
        assert_close(&[fit.concordance], &[c], 1e-12, "concordance");
    }
}

/// Constant curves with the values `x`.
fn fit_constant(
    x: &[f64],
    z: Option<&[f64]>,
    times: &[f64],
    events: &[bool],
) -> Result<FregreCoxResult, FdarError> {
    let data = FdMatrix::from_column_major(x.repeat(3), x.len(), 3).unwrap();
    let z = z.map(|z| one_column(z.to_vec()));
    let argvals = [0.0, 0.5, 1.0];
    fregre_cox(
        &data,
        times,
        events,
        &argvals,
        z.as_ref(),
        1,
        CoxTies::Efron,
    )
}

fn assert_fails(result: Result<FregreCoxResult, FdarError>, text: &str) {
    match result {
        Err(FdarError::ComputationFailed { detail, .. }) => {
            assert!(detail.contains(text), "{detail}");
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn cox_infinite_coefficients_are_an_error() {
    const INFINITE: &str = "no finite maximum";
    let times = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let all = [true; 6];
    // The larger the curve, the earlier the event.
    let x = [9.0, 7.0, 6.5, 3.0, 2.0, 0.0];
    assert_fails(fit_constant(&x, None, &times, &all), INFINITE);
    // One pair in the other order: finite.
    let x = [9.0, 7.0, 6.5, 2.0, 3.0, 0.0];
    let fit = fit_constant(&x, None, &times, &all).unwrap();
    assert!(fit.beta_t[0] > 0.5 && fit.beta_t[0] < 10.0);
    // Only events have the covariate 1, and the curves alone do not separate.
    let events = [true, false, true, false, true, false];
    let z = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
    let x = [0.3, 0.1, 0.5, 0.9, 0.2, 0.7];
    assert!(fit_constant(&x, None, &times, &events).is_ok());
    assert_fails(fit_constant(&x, Some(&z), &times, &events), INFINITE);
    // The combination x + z separates, neither x nor z does.
    let (x, z) = (
        [6.0, 1.0, 5.0, 0.0, 3.0, -4.0],
        [0.0, 4.0, -1.0, 3.0, -1.0, 5.0],
    );
    assert!(fit_constant(&x, None, &times, &all).is_ok());
    assert!(fit_constant(&z, None, &times, &all).is_ok());
    assert_fails(fit_constant(&x, Some(&z), &times, &all), INFINITE);
}

#[test]
fn cox_coefficients_that_are_not_determined_are_an_error() {
    const TEXT: &str = "do not determine";
    let times = [1.0, 2.0, 3.0, 4.0, 5.0];
    let x = [0.3, 0.9, 0.5, 0.1, 0.7];
    let all = [true; 5];
    let collinear = x.map(|x| 5.0 - 1e6 * x);
    assert_fails(fit_constant(&x, Some(&collinear), &times, &all), TEXT);
    assert_fails(fit_constant(&x, Some(&[0.1; 5]), &times, &all), TEXT);
    // The only event is at the last time, so that nobody else is at risk.
    let last = [false, false, false, false, true];
    assert_fails(fit_constant(&x, None, &times, &last), TEXT);
    // Only the curve censored before the first event is different.
    let x = [1.0, 0.0, 0.0, 0.0, 0.0];
    let events = [false, true, true, true, true];
    assert_fails(fit_constant(&x, None, &times, &events), TEXT);
    // Curves of one component.
    let data = FdMatrix::from_column_major([0.3, 0.9, 0.5, 0.1, 0.7].repeat(3), 5, 3).unwrap();
    let fit = fregre_cox(&data, &times, &all, &[0.0, 0.5, 1.0], None, 2, TIES[0]);
    assert_fails(fit, TEXT);
}

/// If all events are at one time and nobody is censored, the likelihood is largest for coefficients of 0.
#[test]
fn cox_with_equal_times() {
    let x = [0.3, 0.9, 0.5, 0.1, 0.7];
    let fit = fit_constant(&x, None, &[2.0; 5], &[true; 5]).unwrap();
    assert!(fit.coefficients[0].abs() < 1e-9 && fit.std_errors[0] > 0.1);
    assert!(fit.concordance.is_nan());
    // Efron: 1/5 + 1/4 + 1/3 + 1/2 + 1.
    assert_close(
        &fit.baseline_cumulative_hazard,
        &[137.0 / 60.0],
        1e-9,
        "hazard",
    );
    // With censored curves at the same time the events have another mean.
    let events = [true, true, false, false, true];
    let fit = fit_constant(&x, None, &[2.0; 5], &events).unwrap();
    assert!(fit.beta_t[0] > 0.0);
    // Several events, all at the last time.
    let fit = fit_constant(
        &x,
        None,
        &[1.0, 1.0, 2.0, 2.0, 2.0],
        &[false, false, true, true, true],
    );
    assert!(fit.unwrap().coefficients[0].abs() < 1e-9);
}

#[test]
fn cox_checks_its_input() {
    let x = [0.3, 0.9, 0.5, 0.1, 0.7];
    let times = [1.0, 2.0, 0.0, 4.0, 5.0];
    let events = [true, true, true, false, true];
    let parameter = |times: &[f64], events: &[bool]| match fit_constant(&x, None, times, events) {
        Err(
            FdarError::InvalidParameter { parameter, .. }
            | FdarError::InvalidDimension { parameter, .. },
        ) => parameter,
        other => panic!("{other:?}"),
    };
    let with = |t: f64| [1.0, 2.0, t, 4.0, 5.0];
    assert_eq!(parameter(&with(-0.1), &events), "times");
    assert_eq!(parameter(&with(f64::NAN), &events), "times");
    assert_eq!(parameter(&with(f64::INFINITY), &events), "times");
    assert_eq!(parameter(&times[..4], &events), "times");
    assert_eq!(parameter(&times, &events[..4]), "events");
    assert_eq!(parameter(&times, &[false; 5]), "events");
    // The time 0 is valid, and -0 is the same time.
    let fit = fit_constant(&x, None, &times, &events).unwrap();
    assert_eq!(fit.event_times, [0.0, 1.0, 2.0, 5.0]);
    let tied = fit_constant(&x, None, &[0.0, -0.0, 0.0, 4.0, 5.0], &events).unwrap();
    assert_eq!(tied.event_times, [0.0, 5.0]);

    let new = FdMatrix::zeros(2, 3);
    let z = FdMatrix::zeros(2, 1);
    assert!(predict_fregre_cox(&fit, &new, Some(&z)).is_err());
    assert!(predict_fregre_cox(&fit, &z, None).is_err());
    assert!(predict_fregre_cox_survival(&fit, &new, None, &[-1.0]).is_err());
    assert!(predict_fregre_cox_survival(&fit, &new, None, &[f64::NAN]).is_err());
}

#[test]
fn cox_does_not_depend_on_units_and_order() {
    let e = example();
    let t = grid(41);
    let x = curves(&e.ab, &t);
    let fit = e.fit(2, CoxTies::Efron);
    for unit in [1e-9, 1e9] {
        // Curves, covariate with another origin, and times in other units; the curves in reverse order.
        let scaled = x.as_slice().iter().map(|v| v * unit).collect();
        let scaled = FdMatrix::from_column_major(scaled, 41, 41).unwrap();
        let back: Vec<usize> = (0..41).rev().collect();
        let z = one_column(back.iter().map(|&i| (e.z[i] + 2000.0) / unit).collect());
        let times: Vec<f64> = back.iter().map(|&i| e.times[i] * unit).collect();
        let events: Vec<bool> = back.iter().map(|&i| e.events[i]).collect();
        let data = scaled.select_rows(&back);
        let other = fregre_cox(&data, &times, &events, &t, Some(&z), 2, CoxTies::Efron).unwrap();
        let beta: Vec<f64> = other.beta_t.iter().map(|b| b * unit).collect();
        assert_close(&beta, &fit.beta_t, 1e-8, "beta");
        let se: Vec<f64> = other.beta_se.iter().map(|b| b * unit).collect();
        assert_close(&se, &fit.beta_se, 1e-8, "se");
        assert_close(&[other.gamma[0] / unit], &fit.gamma, 1e-8, "gamma");
        assert_close(
            &[other.log_likelihood, other.wald_test.statistic],
            &[fit.log_likelihood, fit.wald_test.statistic],
            1e-8,
            "tests",
        );
        assert_close(&[other.concordance], &[fit.concordance], 1e-12, "C");
        let at = [3.0, 20.0];
        let s = predict_fregre_cox_survival(&fit, &x, Some(&one_column(e.z.clone())), &at).unwrap();
        let other_at = at.map(|t| t * unit);
        let o = predict_fregre_cox_survival(&other, &data, Some(&z), &other_at).unwrap();
        for (i, &k) in back.iter().enumerate() {
            assert_close(&o.row(i), &s.row(k), 1e-7, "survival");
        }
    }
}

/// `exp` of the linear predictors overflows, but not the results.
#[test]
fn cox_large_linear_predictors() {
    let e = random_example(3, 40, 1e9);
    let x: Vec<f64> = e.ab.iter().map(|ab| ab.0).collect();
    // A curve with the first event and a huge value has no influence: it is always the most likely one.
    let (mut x1, mut t1, mut e1) = (x.clone(), e.times.clone(), e.events.clone());
    x1.push(1e6);
    t1.push(0.0);
    e1.push(true);
    let without = fit_constant(&x, None, &e.times, &e.events).unwrap();
    let with = fit_constant(&x1, None, &t1, &e1).unwrap();
    assert!(with.linear_predictors[40] > 1e5);
    assert_close(&with.beta_t, &without.beta_t, 1e-6, "beta");
    let ll = [with.log_likelihood];
    assert_close(&ll, &[without.log_likelihood], 1e-9, "likelihood");

    // Covariates far from 0: the baseline underflows, the predictions do not.
    let far: Vec<f64> = e.z.iter().map(|z| z + 1e5).collect();
    let near = fit_constant(&x, Some(&e.z), &e.times, &e.events).unwrap();
    let fit = fit_constant(&x, Some(&far), &e.times, &e.events).unwrap();
    assert!([0.0, f64::INFINITY].contains(&fit.baseline_cumulative_hazard[5]));
    let new = FdMatrix::zeros(1, 3);
    let at = [near.event_times[10]];
    let predict = |fit: &FregreCoxResult, z: f64| {
        predict_fregre_cox_survival(fit, &new, Some(&one_column(vec![z])), &at).unwrap()[(0, 0)]
    };
    let (a, b) = (predict(&fit, 1e5 + 1.0), predict(&near, 1.0));
    assert!((a - b).abs() < 1e-7 && b > 0.01 && b < 0.99, "{a} {b}");
}

/// `ncomp` = 0 against refits without each fold and the likelihood by its definition.
#[test]
fn cox_selects_ncomp_by_the_cross_validated_partial_likelihood() {
    let t = grid(21);
    let n = 60;
    let mut rng = StdRng::seed_from_u64(5);
    let mut x = FdMatrix::zeros(n, 21);
    let (mut times, mut events) = (Vec::new(), Vec::new());
    for i in 0..n {
        let c: [f64; 4] = std::array::from_fn(|k| rng.gen_range(-1.0..1.0) / (k + 1) as f64);
        for j in 0..21 {
            x[(i, j)] = (0..4)
                .map(|k| c[k] * (TAU * (k + 1) as f64 * t[j] / 2.0).cos())
                .sum();
        }
        times.push(-f64::ln(rng.gen_range(0.0..1.0)) * (4.0 * c[1] - 2.0 * c[0]).exp());
        events.push(rng.gen_bool(0.8));
    }
    let labels: Vec<usize> = events.iter().map(|&e| usize::from(e)).collect();
    let folds = create_stratified_folds(n, &labels, 5, 42);
    let criterion = |k: usize| -> f64 {
        let of_fold = |fold: usize| {
            let train: Vec<usize> = (0..n).filter(|&i| folds[i] != fold).collect();
            let tt: Vec<f64> = train.iter().map(|&i| times[i]).collect();
            let te: Vec<bool> = train.iter().map(|&i| events[i]).collect();
            let data = x.select_rows(&train);
            let fit = fregre_cox(&data, &tt, &te, &t, None, k, CoxTies::Efron).unwrap();
            let eta = predict_fregre_cox(&fit, &x, None).unwrap();
            log_likelihood(&times, &events, &eta, CoxTies::Efron) - fit.log_likelihood
        };
        (0..5).map(of_fold).sum()
    };
    let values: Vec<f64> = (1..=4).map(criterion).collect();
    let best = (0..4)
        .max_by(|&a, &b| values[a].total_cmp(&values[b]))
        .unwrap()
        + 1;
    let fit = fregre_cox(&x, &times, &events, &t, None, 0, CoxTies::Efron).unwrap();
    assert_eq!(fit.ncomp, best, "{values:?}");
    assert!(best > 1, "{values:?}");
    // Without a maximum for some fold there is nothing to choose from.
    let few = [true, false, false, false, false, false];
    let data = x.select_rows(&[0, 1, 2, 3, 4, 5]);
    let fit = fregre_cox(&data, &times[..6], &few, &t, None, 0, CoxTies::Efron);
    assert_fails(fit, "cannot select ncomp");
}

/// Equal curves have equal linear predictors, also if the scores differ by rounding errors.
#[test]
fn cox_equal_curves_are_ties_in_the_concordance() {
    let e = random_example(11, 60, 1e9);
    let ab: Vec<_> = (0..60).map(|i| e.ab[i % 6]).collect();
    let t = grid(41);
    let fit = fregre_cox(&curves(&ab, &t), &e.times, &e.events, &t, None, 2, TIES[0]).unwrap();
    let group: Vec<f64> = (0..60).map(|i| fit.linear_predictors[i % 6]).collect();
    let expected = concordance(&e.times, &e.events, &group);
    assert_close(&[fit.concordance], &[expected], 1e-12, "concordance");
}
