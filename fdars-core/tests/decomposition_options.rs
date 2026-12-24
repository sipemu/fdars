//! `trend_method` and `bandwidth` of the seasonal decompositions and `l_window` of STL (GH #123).
//!
//! Reference values: R 4.6.2, `stats::stl` and `lm` with `splines::bs`; the calls are at the tests.

use fdars_core::detrend::{
    auto_detrend, decompose_additive, decompose_multiplicative, detrend_linear, detrend_loess,
    detrend_polynomial, stl_decompose, stl_decompose_with_config, try_decompose_additive,
    try_decompose_multiplicative, StlConfig, StlResult,
};
use fdars_core::matrix::FdMatrix;
use std::f64::consts::TAU;

fn row(values: Vec<f64>) -> FdMatrix {
    let m = values.len();
    FdMatrix::from_column_major(values, 1, m).unwrap()
}

/// Two curves with a curved trend, a season of period 2 and a fixed disturbance.
fn curves(t: &[f64]) -> FdMatrix {
    let m = t.len();
    let mut data = FdMatrix::zeros(2, m);
    for (j, &t) in t.iter().enumerate() {
        let noise = ((j * 37) % 11) as f64 / 11.0 - 0.5;
        data[(0, j)] = 6.0 + 0.4 * t + (TAU * t / 2.0).sin() + 0.2 * noise;
        data[(1, j)] = 9.0 - 0.1 * (t - 5.0).powi(2) + (TAU * t / 2.0).cos() + 0.2 * noise;
    }
    data
}

fn grids() -> [Vec<f64>; 2] {
    let even = (0..80).map(|j| j as f64 / 7.9).collect();
    let uneven = (0..80)
        .map(|j| 10.0 * (j as f64 / 79.0).powf(1.4))
        .collect();
    [even, uneven]
}

#[test]
fn trend_method_selects_the_detrending_method() {
    for t in grids() {
        let data = curves(&t);
        for (name, expected) in [
            ("loess", detrend_loess(&data, &t, 0.4, 2)),
            ("linear", detrend_linear(&data, &t)),
            ("polynomial(1)", detrend_polynomial(&data, &t, 1)),
            ("polynomial(2)", detrend_polynomial(&data, &t, 2)),
            ("polynomial(5)", detrend_polynomial(&data, &t, 5)),
            ("auto", auto_detrend(&data, &t)),
        ] {
            let parts = decompose_additive(&data, &t, 2.0, name, 0.4, 2);
            assert_eq!(parts.trend, expected.trend, "{name}");
            let fallible = try_decompose_additive(&data, &t, 2.0, name, 0.4, 2).unwrap();
            assert_eq!(fallible.trend, parts.trend, "{name}");
            assert_eq!(fallible.seasonal, parts.seasonal, "{name}");
        }
    }
}

#[test]
fn every_trend_method_reconstructs_the_data() {
    for t in grids() {
        let data = curves(&t);
        for name in ["loess", "spline", "linear", "polynomial(3)", "auto"] {
            let add = decompose_additive(&data, &t, 2.0, name, 0.3, 2);
            let mul = decompose_multiplicative(&data, &t, 2.0, name, 0.3, 2);
            for i in 0..2 {
                for j in 0..t.len() {
                    let at = (i, j);
                    let sum = add.trend[at] + add.seasonal[at] + add.remainder[at];
                    let product = mul.trend[at] * mul.seasonal[at] * mul.remainder[at];
                    assert!((sum - data[at]).abs() < 1e-12, "{name} {at:?}");
                    assert!((product - data[at]).abs() < 1e-11, "{name} {at:?}");
                }
            }
        }
    }
}

/// R: `fitted(lm(y ~ bs(t, knots = 10 * seq_len(p - 1) / p, degree = 3)))` with p = 4 and 2 pieces.
#[test]
fn spline_trend_is_the_least_squares_spline_of_r() {
    let t: Vec<f64> = (0..40).map(|k| 10.0 * (k as f64 / 39.0).powi(2)).collect();
    let y = (0..40)
        .map(|k| (((k * 37) % 11) as f64 - 5.0) / 5.0 + 0.1 * (k as f64 - 15.0).powi(2) / 10.0)
        .collect();
    let data = row(y);
    let four_pieces = [
        1.51840568346,
        0.843634224628,
        -0.121432698575,
        0.707069522138,
        2.474785025223,
        5.505533738551,
    ];
    let two_pieces = [
        1.372701314301,
        0.891127613054,
        -0.014296994333,
        0.542939408491,
        2.64626008334,
        5.772104792106,
    ];
    // A bandwidth below 0.3 is raised to 0.3, which gives 4 pieces.
    for (bandwidth, expected) in [(0.1, four_pieces), (0.3, four_pieces), (0.5, two_pieces)] {
        let trend = decompose_additive(&data, &t, 1.3, "spline", bandwidth, 1).trend;
        for (j, e) in [0, 7, 15, 23, 31, 39].into_iter().zip(expected) {
            let got = trend[(0, j)];
            assert!((got - e).abs() < 1e-10, "{bandwidth} {j}: {got} {e}");
        }
    }
}

#[test]
fn known_trends_are_recovered() {
    for t in grids() {
        let quadratic: Vec<f64> = t.iter().map(|t| 3.0 + t - 0.2 * t * t).collect();
        let cubic: Vec<f64> = t.iter().map(|t| 3.0 + t - 0.02 * t * t * t).collect();
        for (name, truth) in [
            ("polynomial(2)", &quadratic),
            ("spline", &quadratic),
            ("spline", &cubic),
        ] {
            let r = decompose_additive(&row(truth.clone()), &t, 2.0, name, 0.3, 2);
            for (got, e) in r.trend.as_slice().iter().zip(truth) {
                assert!((got - e).abs() < 1e-10, "{name}: {got} {e}");
            }
            assert!(r.seasonal.as_slice().iter().all(|s| s.abs() < 1e-10));
        }
        // Exponential growth is a line after the logarithm.
        let growth: Vec<f64> = t.iter().map(|t| 2.0 * (0.3 * t).exp()).collect();
        let r = decompose_multiplicative(&row(growth.clone()), &t, 2.0, "linear", 0.3, 2);
        for (got, e) in r.trend.as_slice().iter().zip(&growth) {
            assert!((got / e - 1.0).abs() < 1e-12, "{got} {e}");
        }
    }
}

#[test]
fn unknown_trend_method_is_an_error() {
    let [t, _] = grids();
    let data = curves(&t);
    for name in [
        "",
        "Loess",
        "diff1",
        "polynomial",
        "polynomial(0)",
        "polynomial(x)",
        "stl",
    ] {
        for (r, fallible) in [
            (
                decompose_additive(&data, &t, 2.0, name, 0.3, 2),
                try_decompose_additive(&data, &t, 2.0, name, 0.3, 2),
            ),
            (
                decompose_multiplicative(&data, &t, 2.0, name, 0.3, 2),
                try_decompose_multiplicative(&data, &t, 2.0, name, 0.3, 2),
            ),
        ] {
            for part in [&r.trend, &r.seasonal, &r.remainder] {
                assert_eq!(part.shape(), data.shape());
                assert!(part.as_slice().iter().all(|v| v.is_nan()), "{name}");
            }
            let message = fallible.unwrap_err().to_string();
            assert!(message.contains("trend_method"), "{message}");
        }
    }
    // An unknown name gives NaN also with a period that gives zero parts otherwise.
    let r = decompose_additive(&data, &t, -1.0, "stl", 0.3, 2);
    assert!(r.trend.as_slice().iter().all(|v| v.is_nan()));
    // More coefficients than points.
    assert!(try_decompose_additive(&data, &t, 2.0, "polynomial(80)", 0.3, 2).is_err());
    let r = decompose_additive(&data, &t, 2.0, "polynomial(80)", 0.3, 2);
    assert!(r.trend.as_slice().iter().all(|v| v.is_nan()));
}

#[test]
fn a_bad_curve_gets_nan_and_leaves_the_others_alone() {
    let [t, _] = grids();
    let clean = curves(&t);
    let mut dirty = clean.clone();
    dirty[(1, 7)] = f64::NAN;
    for name in ["loess", "spline", "linear", "polynomial(3)"] {
        let a = decompose_additive(&clean, &t, 2.0, name, 0.3, 2);
        let b = decompose_additive(&dirty, &t, 2.0, name, 0.3, 2);
        for (a, b) in [
            (&a.trend, &b.trend),
            (&a.seasonal, &b.seasonal),
            (&a.remainder, &b.remainder),
        ] {
            assert_eq!(a.row(0), b.row(0), "{name}");
            assert!(b.row(1).iter().all(|v| v.is_nan()), "{name}");
        }
    }
}

/// The documented lower limit of the bandwidth.
#[test]
fn bandwidth_is_at_least_0_3() {
    let [t, _] = grids();
    let data = curves(&t);
    for name in ["loess", "spline"] {
        let trend = |bandwidth| decompose_additive(&data, &t, 2.0, name, bandwidth, 2).trend;
        assert_eq!(trend(0.05), trend(0.3), "{name}");
        assert_ne!(trend(0.6), trend(0.3), "{name}");
    }
}

/// 30 periods of 7 points without calls to the math library.
fn series_of_period_7() -> FdMatrix {
    let season = [3.0, 1.0, -2.0, 0.0, 2.0, -1.0, -3.0];
    let value = |j: usize| {
        let x = j as f64;
        5.0 + 0.02 * x - 1e-4 * x * x + season[j % 7] + (((j * 37) % 11) as f64 - 5.0) / 5.0
    };
    row((0..210).map(value).collect())
}

fn stl(data: &FdMatrix, period: usize, l_window: Option<usize>, robust: bool) -> StlResult {
    stl_decompose(
        data,
        period,
        Some(7),
        Some(15),
        l_window,
        robust,
        Some(1),
        None,
    )
}

/// R: `stl(ts(y, frequency = 7), s.window = 7, s.degree = 1, t.window = 15, l.window = l, s.jump = 1,
/// t.jump = 1, l.jump = 1, inner = 1, outer = 0)`, at points where the ends have no influence.
#[test]
fn l_window_gives_the_low_pass_filter_of_r() {
    let points = [96, 100, 104, 108, 112];
    let reference = [
        (
            3,
            [
                -0.780461787578,
                -1.638931886337,
                -2.761272761479,
                0.16570777327,
                3.033000759053,
            ],
            [
                6.034202819453,
                5.937905963218,
                6.043780270587,
                6.006441984575,
                5.911388081635,
            ],
        ),
        (
            7,
            [
                -0.780861818407,
                -1.638035122989,
                -2.761329509821,
                0.165899252151,
                3.034093935506,
            ],
            [
                6.034213290309,
                5.937590283462,
                6.043741974253,
                6.006362953268,
                5.911093333898,
            ],
        ),
        (
            25,
            [
                -0.781483907571,
                -1.632672273388,
                -2.761292299334,
                0.166893329235,
                3.039204237088,
            ],
            [
                6.032893250533,
                5.93483406315,
                6.042240263965,
                6.004652645242,
                5.908405715215,
            ],
        ),
        (
            41,
            [
                -0.777499107098,
                -1.62937571702,
                -2.757391729553,
                0.170691189932,
                3.042531996116,
            ],
            [
                6.029135291543,
                5.931239743421,
                6.038502519956,
                6.000939126411,
                5.904803849336,
            ],
        ),
    ];
    let data = series_of_period_7();
    for (l_window, seasonal, trend) in reference {
        let r = stl(&data, 7, Some(l_window), false);
        for (k, j) in points.into_iter().enumerate() {
            let (s, t) = (r.seasonal[(0, j)], r.trend[(0, j)]);
            assert!((s - seasonal[k]).abs() < 1e-10, "{l_window} {j}: {s}");
            assert!((t - trend[k]).abs() < 1e-10, "{l_window} {j}: {t}");
        }
    }
}

#[test]
fn l_window_is_used_only_if_it_is_set() {
    let data = series_of_period_7();
    for period in [7, 12] {
        for robust in [false, true] {
            let default = stl(&data, period, None, robust);
            // LOESS over 3 points gives each point its own value.
            for narrow in [0, 3] {
                let r = stl(&data, period, Some(narrow), robust);
                assert_eq!(r.seasonal, default.seasonal);
                assert_eq!(r.trend, default.trend);
            }
            let wide = stl(&data, period, Some(25), robust);
            assert_ne!(wide.seasonal, default.seasonal);
            // An even window is raised to the next odd one, as in R.
            let even = stl(&data, period, Some(24), robust);
            assert_eq!(wide.seasonal, even.seasonal);
        }
    }
    let mut config = StlConfig::default();
    config.l_window = Some(25);
    assert_eq!(
        stl_decompose_with_config(&data, 7, &config).seasonal,
        stl_decompose(&data, 7, None, None, Some(25), false, None, None).seasonal
    );
}
