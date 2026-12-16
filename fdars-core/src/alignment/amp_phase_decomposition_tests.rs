use super::*;
use crate::alignment::{alignment_quality, KarcherMeanResult};

// Reference data and values generated with scikit-fda 0.10.1 (numpy 2.3.5,
// scipy 1.17.1, Python 3.14):
//
//   rng = np.random.default_rng(87); n, m = 6, 21; t = np.linspace(0, 1, m)
//   X[i] = a*exp(-((t-0.5-s)**2)/0.02) + b*t + 0.1*sin(3*pi*t + i),
//          a = 1+0.3 N(0,1), s = 0.15 N(0,1), b = 0.2 N(0,1);  X = np.round(X, 6)
//   Y = np.round(FisherRaoElasticRegistration().fit_transform(FDataGrid(X, t))
//                .data_matrix[..., 0], 6)
//   AmplitudePhaseDecomposition().stats(FDataGrid(X, t), FDataGrid(Y, t))
//
// scikit-fda integrates with scipy.integrate.simpson, which equals fdars's
// composite Simpson weights for an odd number of uniform points (m = 21).
const SKFDA_X: [[f64; 21]; 6] = [
    [
        1.1e-05, 0.050335, 0.091383, 0.118139, 0.136923, 0.175555, 0.285236, 0.508272, 0.809958,
        1.049309, 1.073101, 0.863909, 0.559857, 0.319194, 0.201306, 0.17338, 0.179276, 0.182068,
        0.167962, 0.137133, 0.096544,
    ],
    [
        0.084654, 0.096854, 0.097948, 0.114363, 0.203121, 0.430588, 0.797401, 1.166211, 1.319509,
        1.149857, 0.769613, 0.395589, 0.160558, 0.060636, 0.029435, 0.011663, -0.017247, -0.0608,
        -0.112746, -0.163393, -0.203039,
    ],
    [
        0.090933, 0.078005, 0.051796, 0.022895, 0.00744, 0.033255, 0.146914, 0.400289, 0.793062,
        1.207927, 1.445297, 1.381753, 1.085481, 0.740771, 0.483208, 0.335123, 0.258235, 0.217243,
        0.198521, 0.201108, 0.225872,
    ],
    [
        0.014729, -0.028553, -0.05539, -0.03949, 0.052526, 0.238238, 0.479057, 0.671744, 0.715993,
        0.602774, 0.415632, 0.24561, 0.127214, 0.048498, -0.009907, -0.055349, -0.085366,
        -0.095362, -0.083497, -0.052357, -0.008679,
    ],
    [
        -0.07568, -0.096336, -0.095825, -0.074089, -0.035699, 0.011145, 0.056406, 0.090449,
        0.106453, 0.103325, 0.090431, 0.094211, 0.158028, 0.316195, 0.54232, 0.729087, 0.760779,
        0.623202, 0.415726, 0.25015, 0.165323,
    ],
    [
        -0.095892, -0.08626, -0.060805, -0.02803, 0.002184, 0.021598, 0.028369, 0.033727, 0.065122,
        0.151379, 0.284569, 0.395366, 0.395766, 0.265196, 0.07595, -0.077174, -0.152887, -0.168819,
        -0.162247, -0.161006, -0.17792,
    ],
];
const SKFDA_Y: [[f64; 21]; 6] = [
    [
        1.1e-05, 0.025173, 0.050335, 0.118139, 0.175555, 0.2633, 0.419058, 0.628946, 0.857828,
        1.049309, 1.073101, 0.905747, 0.681478, 0.463592, 0.295616, 0.201306, 0.17338, 0.137133,
        0.123603, 0.110074, 0.096544,
    ],
    [
        0.084654, 0.096854, 0.114363, 0.158742, 0.203121, 0.316854, 0.430588, 0.724038, 1.018687,
        1.22753, 1.285579, 1.149857, 0.769613, 0.395589, 0.160558, 0.029435, -0.0608, -0.112746,
        -0.163393, -0.183216, -0.203039,
    ],
    [
        0.090933, 0.00744, 0.033255, 0.10145, 0.197589, 0.349614, 0.557398, 0.793062, 1.207927,
        1.411387, 1.399908, 1.212455, 0.937748, 0.667182, 0.462053, 0.335123, 0.283864, 0.244571,
        0.217243, 0.198521, 0.225872,
    ],
    [
        0.014729, -0.03949, -0.008818, 0.021854, 0.052526, 0.145382, 0.238238, 0.398784, 0.543286,
        0.671744, 0.697123, 0.540393, 0.330621, 0.166679, 0.061617, -0.009907, -0.032628,
        -0.055349, -0.070358, -0.085366, -0.008679,
    ],
    [
        -0.07568, -0.074089, -0.012277, 0.056406, 0.094211, 0.158028, 0.276653, 0.429258, 0.589012,
        0.729087, 0.760779, 0.669061, 0.554043, 0.415726, 0.332938, 0.25015, 0.233185, 0.216219,
        0.199254, 0.182288, 0.165323,
    ],
    [
        -0.095892, -0.089471, -0.077775, -0.060805, -0.02803, 0.021598, 0.065122, 0.151379,
        0.284569, 0.395366, 0.395766, 0.297838, 0.170573, 0.037669, -0.077174, -0.127649,
        -0.158198, -0.168819, -0.161006, -0.169463, -0.17792,
    ],
];

const SKFDA_R_SQUARED: f64 = 0.5553088889238225;
const SKFDA_MSE_AMPLITUDE: f64 = 0.03593246319338783;
const SKFDA_MSE_PHASE: f64 = 0.04487073322407428;
const SKFDA_C_R: f64 = 0.8570099082223467;
/// `np.mean(simpson((X - X.mean(0))**2, x=t))`
const SKFDA_MSE_TOTAL: f64 = 0.08080319641746204;

fn grid(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1) as f64).collect()
}

fn mat(rows: &[[f64; 21]; 6]) -> FdMatrix {
    let mut out = FdMatrix::zeros(6, 21);
    for (i, r) in rows.iter().enumerate() {
        for (j, &v) in r.iter().enumerate() {
            out[(i, j)] = v;
        }
    }
    out
}

fn assert_rel(actual: f64, expected: f64, rel: f64, label: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-300);
    assert!(
        err < rel,
        "{label}: fdars={actual:.17e} reference={expected:.17e} rel.err={err:.2e} >= {rel:.0e}"
    );
}

#[test]
fn golden_matches_scikit_fda_amplitude_phase_decomposition() {
    let t = grid(21);
    let d = amplitude_phase_decomposition(&mat(&SKFDA_X), &mat(&SKFDA_Y), &t).unwrap();
    assert_rel(d.r_squared, SKFDA_R_SQUARED, 1e-12, "r_squared");
    assert_rel(d.mse_amplitude, SKFDA_MSE_AMPLITUDE, 1e-12, "mse_amplitude");
    assert_rel(d.mse_phase, SKFDA_MSE_PHASE, 1e-12, "mse_phase");
    assert_rel(d.c_r, SKFDA_C_R, 1e-12, "c_r");
    assert_rel(d.mse_total, SKFDA_MSE_TOTAL, 1e-12, "mse_total");
}

/// Pins how `alignment_quality`'s (unscaled) split relates to the Kneip–Ramsay
/// one on the same scikit-fda data: total variance is identical, amplitude
/// variance lacks the `C_R` factor, so its phase ratio is NOT scikit-fda's R²
/// unless `C_R == 1` (documented deviation, GH #87).
#[test]
fn alignment_quality_relation_to_kneip_ramsay() {
    let t = grid(21);
    let x = mat(&SKFDA_X);
    let y = mat(&SKFDA_Y);
    let mut ident = FdMatrix::zeros(6, 21);
    for i in 0..6 {
        for (j, &tj) in t.iter().enumerate() {
            ident[(i, j)] = tj;
        }
    }
    let km = KarcherMeanResult::new(
        crate::fdata::mean_1d(&y),
        vec![0.0; 21],
        ident,
        y.clone(),
        1,
        true,
        None,
    );
    let q = alignment_quality(&x, &km, &t);
    assert_rel(q.total_variance, SKFDA_MSE_TOTAL, 1e-12, "total_variance");
    assert_rel(
        q.amplitude_variance,
        SKFDA_MSE_AMPLITUDE / SKFDA_C_R,
        1e-12,
        "amplitude_variance",
    );
    let unscaled_ratio = (SKFDA_MSE_TOTAL - SKFDA_MSE_AMPLITUDE / SKFDA_C_R) / SKFDA_MSE_TOTAL;
    assert_rel(
        q.phase_amplitude_ratio,
        unscaled_ratio,
        1e-12,
        "phase_amplitude_ratio",
    );
    // The two estimands genuinely differ on this data (C_R ≈ 0.857).
    assert!((q.phase_amplitude_ratio - SKFDA_R_SQUARED).abs() > 0.05);
}

#[test]
fn identity_registration_has_no_phase() {
    let t = grid(21);
    let x = mat(&SKFDA_X);
    let d = amplitude_phase_decomposition(&x, &x, &t).unwrap();
    assert!((d.c_r - 1.0).abs() < 1e-15);
    assert!(d.mse_phase.abs() < 1e-15);
    assert!(d.r_squared.abs() < 1e-12);
    assert_rel(
        d.mse_amplitude,
        d.mse_total,
        1e-12,
        "mse_amplitude == mse_total",
    );
}

#[test]
fn decomposition_is_additive_and_scale_invariant() {
    let t = grid(21);
    let x = mat(&SKFDA_X);
    let y = mat(&SKFDA_Y);
    let d = amplitude_phase_decomposition(&x, &y, &t).unwrap();
    assert!((d.mse_amplitude + d.mse_phase - d.mse_total).abs() < 1e-15);

    let k = 3.0;
    let mut xs = x.clone();
    let mut ys = y.clone();
    for v in xs.as_mut_slice() {
        *v *= k;
    }
    for v in ys.as_mut_slice() {
        *v *= k;
    }
    let ds = amplitude_phase_decomposition(&xs, &ys, &t).unwrap();
    assert_rel(
        ds.r_squared,
        d.r_squared,
        1e-12,
        "r_squared scale-invariant",
    );
    assert_rel(ds.c_r, d.c_r, 1e-12, "c_r scale-invariant");
    assert_rel(
        ds.mse_total,
        k * k * d.mse_total,
        1e-12,
        "mse_total scales by k^2",
    );
}

#[test]
fn validation_errors() {
    let t = grid(21);
    let x = mat(&SKFDA_X);
    let short = FdMatrix::zeros(5, 21);
    assert!(matches!(
        amplitude_phase_decomposition(&x, &short, &t),
        Err(FdarError::InvalidDimension { .. })
    ));
    assert!(matches!(
        amplitude_phase_decomposition(&x, &x, &t[..20]),
        Err(FdarError::InvalidDimension { .. })
    ));
    let zeros = FdMatrix::zeros(6, 21);
    assert!(matches!(
        amplitude_phase_decomposition(&x, &zeros, &t),
        Err(FdarError::ComputationFailed { .. })
    ));
    let one = FdMatrix::zeros(6, 1);
    assert!(matches!(
        amplitude_phase_decomposition(&one, &one, &[0.0]),
        Err(FdarError::InvalidParameter { .. })
    ));
}
