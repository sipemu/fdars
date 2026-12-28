//! `StlVariant::Cleveland` against R's `stl`, sums of trend and differences, and groups of `ssa` (GH #154).
//!
//! Reference values: R 4.6.2, `stats::stl` with `s.degree = 1, s.jump = 1, t.jump = 1, l.jump = 1` and the
//! arguments at the constants: index, seasonal part and trend, and sums of squares over all points.

use fdars_core::detrend::{
    detrend_diff, stl_decompose, stl_decompose_with_config, try_stl_decompose_with_config,
    StlConfig, StlResult, StlVariant,
};
use fdars_core::matrix::FdMatrix;
use fdars_core::seasonal::ssa;

fn row(y: &[f64]) -> FdMatrix {
    FdMatrix::from_column_major(y.to_vec(), 1, y.len()).unwrap()
}

fn cleveland(s_window: usize) -> StlConfig {
    let mut config = StlConfig::default();
    config.s_window = Some(s_window);
    config.variant = StlVariant::Cleveland;
    config
}

fn assert_points(r: &StlResult, points: &[(usize, f64, f64)], tolerance: f64) {
    for &(j, seasonal, trend) in points {
        let found = (r.seasonal[(0, j)], r.trend[(0, j)]);
        assert!(
            (found.0 - seasonal).abs() < tolerance && (found.1 - trend).abs() < tolerance,
            "{j}: {found:?}, R: {seasonal}, {trend}"
        );
    }
}

fn compare(
    y: &[f64],
    period: usize,
    config: &StlConfig,
    points: &[(usize, f64, f64)],
    squares: (f64, f64),
) -> StlResult {
    let r = try_stl_decompose_with_config(&row(y), period, config).unwrap();
    assert_points(&r, points, 1e-9);
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    let sum = |v: &FdMatrix, c: f64| v.as_slice().iter().map(|v| (v - c).powi(2)).sum::<f64>();
    let found = (sum(&r.seasonal, 0.0), sum(&r.trend, mean));
    assert!((found.0 / squares.0 - 1.0).abs() < 1e-10, "{found:?}");
    assert!((found.1 / squares.1 - 1.0).abs() < 1e-10, "{found:?}");
    for j in 0..y.len() {
        let total = r.trend[(0, j)] + r.seasonal[(0, j)] + r.remainder[(0, j)];
        assert!((total - y[j]).abs() < 1e-12 * y[j].abs());
    }
    r
}

#[test]
fn cleveland_is_the_stl_of_r() {
    let r = compare(&NOTTEM, 12, &cleveland(7), &NOTTEM_12, NOTTEM_12_SQUARES);
    assert_eq!((r.s_window, r.t_window, r.l_window), (7, 23, Some(13)));
    assert_eq!((r.inner_iterations, r.outer_iterations), (2, 1));
    compare(&NOTTEM, 7, &cleveland(11), &NOTTEM_7, NOTTEM_7_SQUARES);
    // Less than three periods: the windows are longer than the cycle-subseries.
    compare(
        &NOTTEM[..27],
        12,
        &cleveland(7),
        &NOTTEM_SHORT,
        NOTTEM_SHORT_SQUARES,
    );
    compare(&CO2, 12, &cleveland(7), &CO2_12, CO2_12_SQUARES);
    compare(&CO2, 12, &cleveland(35), &CO2_35, CO2_35_SQUARES);

    let mut config = cleveland(35);
    config.t_window = Some(31);
    // Even windows are raised to the next odd number, as in R.
    config.l_window = Some(20);
    compare(
        &NOTTEM,
        12,
        &config,
        &NOTTEM_WINDOWS,
        NOTTEM_WINDOWS_SQUARES,
    );
}

/// With 15 robustness iterations R's `stl` uses a wrong median of the absolute remainder in some of them (its
/// weights do not fit to its own remainder), so R is the reference for the first 6, where they fit.
#[test]
fn robust_cleveland() {
    let mut config = cleveland(7);
    config.robust = true;
    let r = try_stl_decompose_with_config(&row(&NOTTEM), 12, &config).unwrap();
    assert_eq!((r.inner_iterations, r.outer_iterations), (1, 16));
    assert_points(&r, &NOTTEM_ROBUST_FULL, 1e-9);
    let r = try_stl_decompose_with_config(&row(&CO2), 12, &config).unwrap();
    assert_points(&r, &CO2_ROBUST_FULL, 1e-8);
    assert!(r.weights.as_slice().iter().all(|w| (0.0..=1.0).contains(w)));

    config.outer_iterations = Some(7);
    compare(&NOTTEM, 12, &config, &NOTTEM_ROBUST, NOTTEM_ROBUST_SQUARES);
}

/// The default loses a part of a season that repeats exactly near the ends.
#[test]
fn cleveland_keeps_an_exact_season_and_line() {
    for period in [2, 5, 12] {
        for m in [2 * period, 2 * period + 1, 5 * period + 3] {
            let season = |j: usize| ((j % period) as f64 * 2.3).sin();
            let mean = (0..period).map(season).sum::<f64>() / period as f64;
            let y: Vec<f64> = (0..m).map(|j| season(j) + 0.1 * j as f64).collect();
            let r = stl_decompose_with_config(&row(&y), period, &cleveland(7));
            for j in 0..m {
                assert!((r.seasonal[(0, j)] - season(j) + mean).abs() < 1e-10);
                assert!(r.remainder[(0, j)].abs() < 1e-10);
            }
        }
    }
}

#[test]
fn the_default_variant_is_stl_decompose() {
    let x = row(&NOTTEM);
    assert_eq!(StlConfig::default().variant, StlVariant::Truncated);
    let a = stl_decompose(&x, 12, None, None, None, true, None, None);
    let mut config = StlConfig::default();
    config.robust = true;
    let b = stl_decompose_with_config(&x, 12, &config);
    assert_eq!(
        (&a.trend, &a.seasonal, &a.weights),
        (&b.trend, &b.seasonal, &b.weights)
    );
    assert_eq!((b.l_window, b.outer_iterations), (None, 15));
}

#[test]
fn cleveland_treats_bad_input_like_the_default() {
    let mut x = FdMatrix::zeros(3, 24);
    for i in 0..3 {
        for j in 0..24 {
            x[(i, j)] = NOTTEM[20 * i + j];
        }
    }
    let good = stl_decompose_with_config(&x, 12, &cleveland(7));
    x[(1, 5)] = f64::NAN;
    let r = stl_decompose_with_config(&x, 12, &cleveland(7));
    for j in 0..24 {
        assert!(r.trend[(1, j)].is_nan() && r.weights[(1, j)].is_nan());
        assert_eq!(r.seasonal[(2, j)], good.seasonal[(2, j)]);
    }
    assert!(try_stl_decompose_with_config(&x, 12, &cleveland(7)).is_err());
    for period in [0, 1, 13] {
        let r = stl_decompose_with_config(&x, period, &cleveland(7));
        assert!(r.trend.as_slice().iter().all(|v| v.is_nan()) && r.s_window == 0);
    }
    let mut config = cleveland(7);
    config.inner_iterations = Some(0);
    assert!(try_stl_decompose_with_config(&good.trend, 12, &config).is_err());
}

/// The trend is the value predicted from the points before: the last one, or the line through the last two.
/// It was the curve itself for order 2.
#[test]
fn trend_plus_differences_give_the_curve_back() {
    for order in [1, 2] {
        for y in [&NOTTEM[..], &CO2[..], &NOTTEM[..order + 1]] {
            let m = y.len();
            let r = detrend_diff(&row(y), order);
            for j in 0..order {
                assert_eq!(r.trend[(0, j)], y[j]);
                // No differences are left for the last points.
                assert_eq!(r.detrended[(0, m - 1 - j)], 0.0);
            }
            for j in order..m {
                let predicted = match order {
                    1 => y[j - 1],
                    _ => 2.0 * y[j - 1] - y[j - 2],
                };
                assert!(
                    (r.trend[(0, j)] - predicted).abs() < 1e-12 * y[j],
                    "{order}, {j}"
                );
                let total = r.trend[(0, j)] + r.detrended[(0, j - order)];
                assert!((total - y[j]).abs() < 1e-12 * y[j]);
            }
        }
    }
}

/// A given group does not depend on the other one, and the noise has all components of neither group.
#[test]
fn ssa_with_one_group_leaves_the_rest_in_the_noise() {
    let both = ssa(&NOTTEM, Some(24), None, Some(&[0]), Some(&[1, 2]));
    let trend = ssa(&NOTTEM, Some(24), None, Some(&[0]), None);
    let seasonal = ssa(&NOTTEM, Some(24), None, None, Some(&[1, 2]));
    assert_eq!(
        (&trend.trend, &seasonal.seasonal),
        (&both.trend, &both.seasonal)
    );
    assert!(trend
        .seasonal
        .iter()
        .chain(&seasonal.trend)
        .all(|&v| v == 0.0));
    assert!(both.seasonal.iter().any(|v| v.abs() > 5.0));
    for j in 0..NOTTEM.len() {
        assert!((trend.noise[j] - both.seasonal[j] - both.noise[j]).abs() < 1e-10);
        assert!((seasonal.noise[j] - both.trend[j] - both.noise[j]).abs() < 1e-10);
    }
}

/// `datasets::nottem`: monthly temperatures in Nottingham, 1920 to 1939.
const NOTTEM: [f64; 240] = [
    40.6, 40.8, 44.4, 46.7, 54.1, 58.5, 57.7, 56.4, 54.3, 50.5, 42.9, 39.8, 44.2, 39.8, 45.1, 47.0,
    54.1, 58.7, 66.3, 59.9, 57.0, 54.2, 39.7, 42.8, 37.5, 38.7, 39.5, 42.1, 55.7, 57.8, 56.8, 54.3,
    54.3, 47.1, 41.8, 41.7, 41.8, 40.1, 42.9, 45.8, 49.2, 52.7, 64.2, 59.6, 54.4, 49.2, 36.3, 37.6,
    39.3, 37.5, 38.3, 45.5, 53.2, 57.7, 60.8, 58.2, 56.4, 49.8, 44.4, 43.6, 40.0, 40.5, 40.8, 45.1,
    53.8, 59.4, 63.5, 61.0, 53.0, 50.0, 38.1, 36.3, 39.2, 43.4, 43.4, 48.9, 50.6, 56.8, 62.5, 62.0,
    57.5, 46.7, 41.6, 39.8, 39.4, 38.5, 45.3, 47.1, 51.7, 55.0, 60.4, 60.5, 54.7, 50.3, 42.3, 35.2,
    40.8, 41.1, 42.8, 47.3, 50.9, 56.4, 62.2, 60.5, 55.4, 50.2, 43.0, 37.3, 34.8, 31.3, 41.0, 43.9,
    53.1, 56.9, 62.5, 60.3, 59.8, 49.2, 42.9, 41.9, 41.6, 37.1, 41.2, 46.9, 51.2, 60.4, 60.1, 61.6,
    57.0, 50.9, 43.0, 38.8, 37.1, 38.4, 38.4, 46.5, 53.5, 58.4, 60.6, 58.2, 53.8, 46.6, 45.5, 40.6,
    42.4, 38.4, 40.3, 44.6, 50.9, 57.0, 62.1, 63.5, 56.3, 47.3, 43.6, 41.8, 36.2, 39.3, 44.5, 48.7,
    54.2, 60.8, 65.5, 64.9, 60.1, 50.2, 42.1, 35.8, 39.4, 38.2, 40.4, 46.9, 53.4, 59.6, 66.5, 60.4,
    59.2, 51.2, 42.8, 45.8, 40.0, 42.6, 43.5, 47.1, 50.0, 60.5, 64.6, 64.0, 56.8, 48.6, 44.2, 36.4,
    37.3, 35.0, 44.0, 43.9, 52.7, 58.6, 60.0, 61.1, 58.1, 49.6, 41.6, 41.3, 40.8, 41.0, 38.4, 47.4,
    54.1, 58.6, 61.4, 61.8, 56.3, 50.9, 41.4, 37.1, 42.1, 41.2, 47.3, 46.6, 52.4, 59.0, 59.6, 60.4,
    57.0, 50.7, 47.8, 39.2, 39.4, 40.9, 42.4, 47.8, 52.4, 58.0, 60.7, 61.8, 58.2, 46.7, 46.6, 37.8,
];
/// `datasets::co2`: monthly CO2 concentrations at Mauna Loa, 1959 to 1997.
const CO2: [f64; 468] = [
    315.42, 316.31, 316.5, 317.56, 318.13, 318.0, 316.39, 314.65, 313.68, 313.18, 314.66, 315.43,
    316.27, 316.81, 317.42, 318.87, 319.87, 319.43, 318.01, 315.74, 314.0, 313.68, 314.84, 316.03,
    316.73, 317.54, 318.38, 319.31, 320.42, 319.61, 318.42, 316.63, 314.83, 315.16, 315.94, 316.85,
    317.78, 318.4, 319.53, 320.42, 320.85, 320.45, 319.45, 317.25, 316.11, 315.27, 316.53, 317.53,
    318.58, 318.92, 319.7, 321.22, 322.08, 321.31, 319.58, 317.61, 316.05, 315.83, 316.91, 318.2,
    319.41, 320.07, 320.74, 321.4, 322.06, 321.73, 320.27, 318.54, 316.54, 316.71, 317.53, 318.55,
    319.27, 320.28, 320.73, 321.97, 322.0, 321.71, 321.05, 318.71, 317.66, 317.14, 318.7, 319.25,
    320.46, 321.43, 322.23, 323.54, 323.91, 323.59, 322.24, 320.2, 318.48, 317.94, 319.63, 320.87,
    322.17, 322.34, 322.88, 324.25, 324.83, 323.93, 322.38, 320.76, 319.1, 319.24, 320.56, 321.8,
    322.4, 322.99, 323.73, 324.86, 325.4, 325.2, 323.98, 321.95, 320.18, 320.09, 321.16, 322.74,
    323.83, 324.26, 325.47, 326.5, 327.21, 326.54, 325.72, 323.5, 322.22, 321.62, 322.69, 323.95,
    324.89, 325.82, 326.77, 327.97, 327.91, 327.5, 326.18, 324.53, 322.93, 322.9, 323.85, 324.96,
    326.01, 326.51, 327.01, 327.62, 328.76, 328.4, 327.2, 325.27, 323.2, 323.4, 324.63, 325.85,
    326.6, 327.47, 327.58, 329.56, 329.9, 328.92, 327.88, 326.16, 324.68, 325.04, 326.34, 327.39,
    328.37, 329.4, 330.14, 331.33, 332.31, 331.9, 330.7, 329.15, 327.35, 327.02, 327.99, 328.48,
    329.18, 330.55, 331.32, 332.48, 332.92, 332.08, 331.01, 329.23, 327.27, 327.21, 328.29, 329.41,
    330.23, 331.25, 331.87, 333.14, 333.8, 333.43, 331.73, 329.9, 328.4, 328.17, 329.32, 330.59,
    331.58, 332.39, 333.33, 334.41, 334.71, 334.17, 332.89, 330.77, 329.14, 328.78, 330.14, 331.52,
    332.75, 333.24, 334.53, 335.9, 336.57, 336.1, 334.76, 332.59, 331.42, 330.98, 332.24, 333.68,
    334.8, 335.22, 336.47, 337.59, 337.84, 337.72, 336.37, 334.51, 332.6, 332.38, 333.75, 334.78,
    336.05, 336.59, 337.79, 338.71, 339.3, 339.12, 337.56, 335.92, 333.75, 333.7, 335.12, 336.56,
    337.84, 338.19, 339.91, 340.6, 341.29, 341.0, 339.39, 337.43, 335.72, 335.84, 336.93, 338.04,
    339.06, 340.3, 341.21, 342.33, 342.74, 342.08, 340.32, 338.26, 336.52, 336.68, 338.19, 339.44,
    340.57, 341.44, 342.53, 343.39, 343.96, 343.18, 341.88, 339.65, 337.81, 337.69, 339.09, 340.32,
    341.2, 342.35, 342.93, 344.77, 345.58, 345.14, 343.81, 342.21, 339.69, 339.82, 340.98, 342.82,
    343.52, 344.33, 345.11, 346.88, 347.25, 346.62, 345.22, 343.11, 340.9, 341.18, 342.8, 344.04,
    344.79, 345.82, 347.25, 348.17, 348.74, 348.07, 346.38, 344.51, 342.92, 342.62, 344.06, 345.38,
    346.11, 346.78, 347.68, 349.37, 350.03, 349.37, 347.76, 345.73, 344.68, 343.99, 345.48, 346.72,
    347.84, 348.29, 349.23, 350.8, 351.66, 351.07, 349.33, 347.92, 346.27, 346.18, 347.64, 348.78,
    350.25, 351.54, 352.05, 353.41, 354.04, 353.62, 352.22, 350.27, 348.55, 348.72, 349.91, 351.18,
    352.6, 352.92, 353.53, 355.26, 355.52, 354.97, 353.75, 351.52, 349.64, 349.83, 351.14, 352.37,
    353.5, 354.55, 355.23, 356.04, 357.0, 356.07, 354.67, 352.76, 350.82, 351.04, 352.69, 354.07,
    354.59, 355.63, 357.03, 358.48, 359.22, 358.12, 356.06, 353.92, 352.05, 352.11, 353.64, 354.89,
    355.88, 356.63, 357.72, 359.07, 359.58, 359.17, 356.94, 354.92, 352.94, 353.23, 354.09, 355.33,
    356.63, 357.1, 358.32, 359.41, 360.23, 359.55, 357.53, 355.48, 353.67, 353.95, 355.3, 356.78,
    358.34, 358.89, 359.95, 361.25, 361.67, 360.94, 359.55, 357.49, 355.84, 356.0, 357.59, 359.05,
    359.98, 361.03, 361.66, 363.48, 363.82, 363.3, 361.94, 359.5, 358.11, 357.8, 359.61, 360.74,
    362.09, 363.29, 364.06, 364.76, 365.45, 365.01, 363.7, 361.54, 359.51, 359.65, 360.8, 362.38,
    363.23, 364.06, 364.61, 366.4, 366.84, 365.68, 364.52, 362.57, 360.24, 360.83, 362.49, 364.34,
];
/// `stl(nottem, s.window = 7)`
const NOTTEM_12: [(usize, f64, f64); 7] = [
    (0, -7.64001424574229, 48.5737127438134),
    (1, -8.88986562203048, 48.6431559762782),
    (12, -7.79719959849407, 49.7559436714515),
    (119, -9.40441066890964, 49.3488712188174),
    (227, -11.2395423855522, 49.7107912410093),
    (238, -2.83770272325458, 49.5037708158447),
    (239, -11.7316111088088, 49.4790826287713),
];
const NOTTEM_12_SQUARES: (f64, f64) = (16489.8485077274, 149.767641576286);
/// `stl(nottem, s.window = 35, t.window = 31, l.window = 21)`
const NOTTEM_WINDOWS: [(usize, f64, f64); 7] = [
    (0, -7.95209889893936, 48.7646193435001),
    (1, -8.87927887600847, 48.8428213948913),
    (12, -8.12334866444488, 49.6247744517943),
    (119, -9.44075113084571, 49.0005935831456),
    (227, -10.5539113077527, 49.6806701291507),
    (238, -4.63077069241991, 49.1342663691849),
    (239, -10.6721855435689, 49.0781986673943),
];
const NOTTEM_WINDOWS_SQUARES: (f64, f64) = (16302.384513895, 110.872876173053);
/// `stl(ts(nottem, frequency = 7), s.window = 11)`
const NOTTEM_7: [(usize, f64, f64); 7] = [
    (0, -0.383808635388128, 42.674637293432),
    (1, -2.67765343551121, 44.7096001053496),
    (7, 0.345607770957083, 52.6301176927235),
    (119, 0.483045785158641, 45.4708442119858),
    (232, -2.87139507763023, 51.4964947920656),
    (238, -1.08190155334248, 49.7812041610383),
    (239, -4.26621406922942, 48.4587054691263),
];
const NOTTEM_7_SQUARES: (f64, f64) = (229.335864174163, 3469.87843877317);
/// `stl(ts(nottem[1:27], frequency = 12), s.window = 7)`
const NOTTEM_SHORT: [(usize, f64, f64); 6] = [
    (0, -5.60233659417801, 47.1410628853578),
    (1, -7.14477197802429, 47.3942544506893),
    (12, -8.20616943691613, 49.8454422095979),
    (14, -6.22001572446439, 50.0327087410426),
    (25, -11.5642601461854, 49.7073371545423),
    (26, -9.81715263448352, 49.654724091485),
];
const NOTTEM_SHORT_SQUARES: (f64, f64) = (1769.85254102732, 35.4243505127746);
/// `stl(nottem, s.window = 7, robust = TRUE, outer = 6)`
const NOTTEM_ROBUST: [(usize, f64, f64); 7] = [
    (0, -7.43618152387377, 48.7521099057777),
    (1, -8.66561037167488, 48.7987249304491),
    (12, -7.53272109134288, 49.360830046515),
    (119, -9.77210131343642, 49.2144392311692),
    (227, -11.3000840822009, 49.6676382843232),
    (238, -2.52847673625312, 49.3288648711371),
    (239, -11.2121768417246, 49.2823541112106),
];
const NOTTEM_ROBUST_SQUARES: (f64, f64) = (16532.2538343718, 122.594912988971);
/// `stl(co2, s.window = 7)`
const CO2_12: [(usize, f64, f64); 7] = [
    (0, -0.0807855928558023, 315.347417499338),
    (1, 0.648418711258759, 315.432546284585),
    (12, -0.121138135682327, 316.410104350604),
    (233, 2.44818387200055, 335.281789467943),
    (455, -0.593113441176083, 363.152480051138),
    (466, -1.99731019111788, 364.330398645004),
    (467, -0.40226828718541, 364.446434470262),
];
const CO2_12_SQUARES: (f64, f64) = (1971.60558386633, 103009.546173392);
/// `stl(co2, s.window = 35)`
const CO2_35: [(usize, f64, f64); 7] = [
    (0, -0.0467879746304865, 315.335282884428),
    (1, 0.545918587972927, 315.418306576598),
    (12, -0.0488580734492323, 316.437330255187),
    (233, 2.32684171211678, 335.291800183649),
    (455, -0.829618981359272, 363.155176540827),
    (466, -2.15057239222027, 364.512243333078),
    (467, -0.818393676307584, 364.668732484097),
];
const CO2_35_SQUARES: (f64, f64) = (1972.95383937153, 103060.793324296);
/// statsmodels 0.15.0: `STL(y, period=12, seasonal=7, robust=True).fit(inner_iter=1, outer_iter=15)`
const NOTTEM_ROBUST_FULL: [(usize, f64, f64); 7] = [
    (0, -7.56808221990455, 48.7835439005092),
    (1, -8.66579130286364, 48.8273869441522),
    (12, -7.6330271555781, 49.3398775012204),
    (119, -9.85831844932941, 49.1938630136094),
    (227, -11.3766303726605, 49.664312921905),
    (238, -2.43196042564377, 49.2744906690863),
    (239, -11.1114700107379, 49.2196733230442),
];
/// statsmodels 0.15.0: `STL(y, period=12, seasonal=7, robust=True).fit(inner_iter=1, outer_iter=15)`
const CO2_ROBUST_FULL: [(usize, f64, f64); 7] = [
    (0, -0.0451708936128829, 315.43716512985),
    (1, 0.699170066939325, 315.508714492781),
    (12, -0.0675608526623282, 316.287930482194),
    (233, 2.45371461800873, 335.281962466055),
    (455, -0.843595569428634, 363.178481021854),
    (466, -1.7140599989718, 364.111296827049),
    (467, -0.812550726655392, 364.196830820725),
];
