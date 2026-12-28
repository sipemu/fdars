//! Bit-identity and correctness tests for the ALN-HYGIENE changes (GH #56):
//! closed-curve SRSF/weight hoisting, outlier threshold options, SRSF
//! pre-smoothing, and the parallelised elastic-FPCA loops.

#![allow(clippy::field_reassign_with_default)]

use crate::alignment::{
    elastic_align_pair_closed_with_options, elastic_outlier_detection,
    karcher_mean_closed_with_options, karcher_mean_with_config, ClosedAlignConfig, ClosedEndPoint,
    ElasticOutlierConfig, WarpOptimConfig,
};
use crate::elastic_fpca::{horiz_fpca, joint_fpca, vert_fpca};
use crate::matrix::FdMatrix;
use crate::test_helpers::ValuePin;

fn grid(m: usize) -> Vec<f64> {
    (0..m).map(|i| i as f64 / (m - 1) as f64).collect()
}

fn fnv(h: &mut u64, xs: &[f64]) {
    for x in xs {
        for b in x.to_bits().to_le_bytes() {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
}

const FNV0: u64 = 0xcbf2_9ce4_8422_2325;

/// Full-rank, non-degenerate probe data: two bumps at curve-specific centres
/// plus a curve-specific low-frequency sinusoid.
fn probe_data(n: usize, m: usize) -> (FdMatrix, Vec<f64>) {
    let t = grid(m);
    let mut d = FdMatrix::zeros(n, m);
    for i in 0..n {
        let c = 0.3 + 0.05 * i as f64;
        for j in 0..m {
            let s = t[j];
            d[(i, j)] = (-(s - c).powi(2) / 0.01).exp()
                + 0.5 * (-(s - c - 0.3).powi(2) / 0.02).exp()
                + 0.1 * (3.0 * s + i as f64).sin();
        }
    }
    (d, t)
}

/// Periodic probe curves (closed-curve tests).
fn periodic_data(n: usize, m: usize) -> (FdMatrix, Vec<f64>) {
    let t = grid(m);
    let tau = 2.0 * std::f64::consts::PI;
    let mut d = FdMatrix::zeros(n, m);
    for i in 0..n {
        let ph = 0.07 * i as f64;
        for j in 0..m {
            let s = t[j] + ph;
            d[(i, j)] = (tau * s).sin() + 0.4 * (2.0 * tau * s).cos() + 0.05 * i as f64;
        }
    }
    (d, t)
}

// ─── 1. Closed-curve rotation search: hoisting is bit-identical ─────────────

/// `cfg` with [`ClosedEndPoint::Separate`]. The curves of `periodic_data` repeat their first point at the end, which is
/// detected by default since GH #175, but the recorded values are those of rotations of all points.
fn all_points(cfg: &WarpOptimConfig) -> ClosedAlignConfig {
    let mut options = ClosedAlignConfig::default();
    options.warp_optim = cfg.clone();
    options.end_point = ClosedEndPoint::Separate;
    options
}

/// FNV-1a hashes recorded on the pre-change code (commit ce810d5f) with the
/// exact same probes. Since GH #102 they are reproduced through the config
/// entry points with the legacy DP ([`WarpOptimConfig::legacy`]); the plain
/// closed functions equal the default config (`optim_tests`).
///
/// GH #175: the rotation search also looks across the start of the curve. This changed the Karcher mean without
/// penalty: the first curve is rotated by 47 instead of 0 samples, and the sum of the squared distances of the
/// aligned curves to the mean fell from 0.07360 to 0.07159. It was recorded again, as values (see [`ValuePin`]),
/// because hashes depend on the libm. Its old hash was `0x334d_75f8_81d2_0205`. The other three did not change.
#[test]
fn closed_curve_hoist_is_bit_identical_to_pre_change() {
    let (d, t) = periodic_data(5, 48);
    let expected: [(f64, u64, Option<u64>); 2] = [
        (0.0, 0xe28e_d3b6_1a64_dd70, None),
        (0.2, 0x1956_4737_9dd0_d6cb, Some(0x4fcf_4d97_18e9_19a7)),
    ];
    for (lam, h_pair, h_k) in expected {
        let mut legacy = WarpOptimConfig::legacy();
        legacy.lambda = lam;
        let r =
            elastic_align_pair_closed_with_options(&d.row(0), &d.row(3), &t, &all_points(&legacy))
                .unwrap();
        let mut h = FNV0;
        fnv(&mut h, &r.gamma);
        fnv(&mut h, &r.f_aligned);
        fnv(&mut h, &[r.distance, r.optimal_rotation as f64]);
        assert_eq!(h, h_pair, "closed pair lam={lam}: got {h:#x}");

        let k = karcher_mean_closed_with_options(&d, &t, 4, 1e-6, &all_points(&legacy)).unwrap();
        let rots: Vec<f64> = k.rotations.iter().map(|&r| r as f64).collect();
        let state = [k.n_iter as f64, f64::from(u8::from(k.converged))];
        let fields: [&[f64]; 6] = [
            &k.mean,
            &k.mean_srsf,
            k.gammas.as_slice(),
            k.aligned_data.as_slice(),
            &rots,
            &state,
        ];
        if let Some(h_k) = h_k {
            let mut h = FNV0;
            fields.iter().for_each(|f| fnv(&mut h, f));
            assert_eq!(h, h_k, "closed karcher lam={lam}: got {h:#x}");
        } else {
            let mut pin = ValuePin::new();
            fields.iter().for_each(|f| pin.push(f));
            pin.assert_close(CLOSED_KARCHER_PIN, 1e-10, "closed karcher lam=0");
        }
    }
}

/// Fields of the closed Karcher mean without penalty, recorded for GH #175.
const CLOSED_KARCHER_PIN: &[f64] = &[
    -1.1546542872747425,
    32.023507593854276,
    27.200705306737383,
    -8.149238332781737,
    1.3287641178379612,
    89.14289634710296,
    206.50204965847124,
    6.191449010946827,
    123.10638297872339,
    123.10638297872339,
    84.24269384983506,
    82.33187056737586,
    23.565022446245212,
    167.71922815636415,
    141.27628234567115,
    -26.129241726310543,
    203.0,
    203.0,
    8351.0,
    115.19999999999999,
    5.0,
    5.0,
    17.0,
    3.0,
];

// ─── 2. Outlier detection: default threshold unchanged ──────────────────────

fn outlier_probe() -> (FdMatrix, Vec<f64>) {
    let (mut d, t) = probe_data(9, 40);
    // Curve 8 is a gross amplitude outlier.
    for j in 0..40 {
        d[(8, j)] = 6.0 * (12.0 * t[j]).cos();
    }
    (d, t)
}

fn pin_outlier(r: &crate::alignment::ElasticOutlierResult, pin: &mut ValuePin) {
    let idx: Vec<f64> = r.outlier_indices.iter().map(|&i| i as f64).collect();
    pin.push(&idx);
    pin.push(&r.distances);
    pin.push(&[r.threshold]);
    pin.push(&r.amplitude_distances);
    pin.push(&r.phase_distances);
}

/// Default outlier detection is unchanged from the pre-change code.
///
/// Originally FNV-1a hashes of the output bits (`0x0495_1ccf_b5c3_d8d6`,
/// `0xf090_a3df_024f_7ab5`); those depend on the platform libm's last-ulp results.
/// The summaries were recorded on 925ef514, which reproduced both hashes
/// bit-for-bit on the recording machine, and are compared at rtol 1e-10.
///
/// Re-pinned for GH #102 (default DP = fdasrvf 2.6.0's; `ElasticOutlierConfig`
/// has no warp-optimiser option): the same outlier (curve 8) is flagged with
/// both thresholds; distance summaries moved by ≤ 4% (e.g. median distances
/// 8.589 → 8.227, mean 10.171 → 10.200).
#[test]
fn outlier_default_is_bit_identical_to_pre_change() {
    let (d, t) = outlier_probe();
    let mut pin = ValuePin::new();
    for use_median in [true, false] {
        let mut cfg = ElasticOutlierConfig::default();
        cfg.use_median = use_median;
        pin_outlier(&elastic_outlier_detection(&d, &t, &cfg).unwrap(), &mut pin);
    }
    pin.assert_close(OUTLIER_DEFAULT_PIN, 1e-10, "outlier default");
}

const OUTLIER_DEFAULT_PIN: &[f64] = &[
    8.0,
    8.0,
    64.0,
    8.0,
    8.227469772549048,
    8.227469772549048,
    32.90704800056357,
    7.02639008307253,
    0.7370662075269478,
    0.7370662075269478,
    0.5432665942781577,
    0.7370662075269478,
    8.227469772549048,
    8.227469772549048,
    32.90704800056357,
    7.02639008307253,
    3.201954814082843,
    3.201954814082843,
    1.2436956056098611,
    1.9434082420707255,
    8.0,
    8.0,
    64.0,
    8.0,
    10.199823309069693,
    10.199823309069693,
    30.66476218795099,
    7.681762818153953,
    0.8613619009405029,
    0.8613619009405029,
    0.7419443243918368,
    0.8613619009405029,
    10.199823309069693,
    10.199823309069693,
    30.66476218795099,
    7.681762818153953,
    2.9982438673906455,
    2.9982438673906455,
    1.0642168155448233,
    1.830276496203719,
];

// ─── 4. Elastic FPCA: parallel loops are bit-identical ──────────────────────

/// The FPCA pins are taken on the Karcher mean of the legacy (pre-#102) DP.
#[test]
fn elastic_fpca_is_bit_identical_to_pre_change() {
    let (d, t) = probe_data(12, 41);
    let km = karcher_mean_with_config(&d, &t, 8, 1e-4, &WarpOptimConfig::legacy()).unwrap();

    let v = vert_fpca(&km, &t, 3).unwrap();
    let mut h = FNV0;
    fnv(&mut h, v.scores.as_slice());
    fnv(&mut h, v.eigenfunctions_q.as_slice());
    fnv(&mut h, v.eigenfunctions_f.as_slice());
    fnv(&mut h, &v.eigenvalues);
    fnv(&mut h, &v.mean_q);
    assert_eq!(h, 0x66f6_1c11_5b81_cb13, "vert_fpca: got {h:#x}");

    let hz = horiz_fpca(&km, &t, 3).unwrap();
    let mut h = FNV0;
    fnv(&mut h, hz.scores.as_slice());
    fnv(&mut h, hz.eigenfunctions_psi.as_slice());
    fnv(&mut h, hz.eigenfunctions_gam.as_slice());
    fnv(&mut h, &hz.eigenvalues);
    fnv(&mut h, &hz.mean_psi);
    fnv(&mut h, hz.shooting_vectors.as_slice());
    assert_eq!(h, 0x9407_b602_44f4_ac0f, "horiz_fpca: got {h:#x}");

    let j = joint_fpca(&km, &t, 3, Some(0.7)).unwrap();
    let mut h = FNV0;
    fnv(&mut h, j.scores.as_slice());
    fnv(&mut h, &j.eigenvalues);
    fnv(&mut h, &[j.balance_c]);
    fnv(&mut h, j.vert_component.as_slice());
    fnv(&mut h, j.horiz_component.as_slice());
    assert_eq!(
        h, 0xa4b6_7860_272c_5e74,
        "joint_fpca bc=Some(0.7): got {h:#x}"
    );

    // Automatic balance_c: re-pinned after GH #84 replaced the search
    // objective (reconstruction error, fdasrsf `find_C`); a value pin, since the
    // search runs through libm (exp/log maps) and bit pins differ across hosts.
    let j = joint_fpca(&km, &t, 3, None).unwrap();
    let mut pin = ValuePin::new();
    pin.push(&[j.balance_c]);
    pin.push(&j.eigenvalues);
    pin.push(j.scores.as_slice());
    pin.assert_close(JOINT_AUTO_C_PIN, 1e-8, "joint_fpca bc=None");
}

const JOINT_AUTO_C_PIN: &[f64] = &[
    3.6608480228317704,
    3.6608480228317704,
    13.401808246271282,
    3.6608480228317704,
    95.30001545617768,
    95.30001545617768,
    4332.079985252092,
    46.59011469047982,
    -4.904623884804948e-7,
    153.94389142706257,
    1048.300170017954,
    -9.0199299684375,
];
