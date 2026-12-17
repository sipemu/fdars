//! Reference tests for the energy-distance test, PERMDISP and stratified
//! permutations (GH #88) against R `energy` 1.7.12 and `vegan` 2.7.8.
//!
//! Golden literals come from
//! `.planning/quick/261216-7c1-…/golden_energy_vegan.R` (output kept next to it
//! as `golden_energy_vegan.out`), run on the **same** distance matrices that
//! [`points`] builds here (R's 1-based `i` = Rust `i + 1`). Statistics are
//! deterministic and compared at 1e-10 relative; permutation p-values (9999
//! permutations on each side) within 4 combined Monte-Carlo standard errors.

// Golden literals are R's `%.17g` output, kept verbatim.
#![allow(clippy::excessive_precision)]

use super::{
    energy_test, permanova, permanova_stratified, permdisp, permdisp_with, permdisp_with_config,
    PermdispConfig, PermdispType,
};
use crate::matrix::FdMatrix;

/// R: `sin(0.37 i c + (c − 1)) (1 + scale·g) + sshift·stratum`, then
/// `x[, 1] += shift·g`.
fn points(
    labels: &[usize],
    scale: f64,
    shift: f64,
    strata: &[usize],
    sshift: f64,
) -> Vec<[f64; 3]> {
    labels
        .iter()
        .enumerate()
        .map(|(i, &g)| {
            let mut p = [0.0; 3];
            for (c, pc) in p.iter_mut().enumerate() {
                let (ir, cr) = ((i + 1) as f64, (c + 1) as f64);
                *pc = (0.37 * ir * cr + c as f64).sin() * (1.0 + scale * g as f64)
                    + sshift * strata[i] as f64;
            }
            p[0] += shift * g as f64;
            p
        })
        .collect()
}

fn dist_matrix(pts: &[[f64; 3]], manhattan: bool) -> FdMatrix {
    let n = pts.len();
    let mut d = FdMatrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            d[(i, j)] = if manhattan {
                (0..3).map(|c| (pts[i][c] - pts[j][c]).abs()).sum::<f64>()
            } else {
                (0..3)
                    .map(|c| (pts[i][c] - pts[j][c]).powi(2))
                    .sum::<f64>()
                    .sqrt()
            };
        }
    }
    d
}

fn rel_close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * b.abs().max(1.0)
}

/// 4 combined MC standard errors (+ one permutation step).
fn mc_tol(p: f64, n_ours: usize, n_ref: usize) -> f64 {
    let v = p * (1.0 - p);
    4.0 * (v / n_ours as f64 + v / n_ref as f64).sqrt() + 1.0 / n_ours as f64
}

fn check_p(ours: f64, reference: f64, what: &str) {
    let tol = mc_tol(reference, 9999, 9999);
    assert!(
        (ours - reference).abs() <= tol,
        "{what}: p {ours} vs R {reference} (tol {tol})"
    );
}

const LABELS_D: [usize; 18] = [0, 1, 2, 0, 1, 2, 0, 1, 0, 1, 0, 2, 0, 2, 1, 0, 1, 2];

fn case_d() -> FdMatrix {
    dist_matrix(&points(&LABELS_D, 0.8, 0.3, &[0; 18], 0.0), false)
}

/// R: `(1:18) %% 3 == 0 | (1:18) == 1`.
fn labels_e() -> Vec<usize> {
    (1..=18usize)
        .map(|i| usize::from(i % 3 == 0 || i == 1))
        .collect()
}

fn case_e() -> FdMatrix {
    dist_matrix(&points(&labels_e(), 0.0, 0.6, &[0; 18], 0.0), true)
}

const LABELS_F: [usize; 24] = [
    0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1,
];

fn strata_f() -> Vec<usize> {
    (0..24).map(|i| i / 8).collect()
}

fn case_f() -> FdMatrix {
    dist_matrix(&points(&LABELS_F, 0.3, 0.0, &strata_f(), 2.0), false)
}

/// `energy::eqdist.etest(as.dist(D[o, o]), sizes, distance = TRUE, R = 9999)` and
/// `energy::edist(...)`, case D (Euclidean, 3 unbalanced groups).
#[test]
fn energy_matches_r_euclidean_three_groups() {
    let r = energy_test(&case_d(), &LABELS_D, None, 9999, 2026).unwrap();
    assert!(
        rel_close(r.statistic, 9.556266878038377, 1e-10),
        "{}",
        r.statistic
    );
    // edist upper triangle (column-major in R: (1,2), (1,3), (2,3)).
    let expected = [
        ((0, 1), 2.2396459255653469),
        ((0, 2), 4.5563034618143021),
        ((1, 2), 2.7603174906587169),
    ];
    for ((g, h), v) in expected {
        assert!(rel_close(r.pairwise[(g, h)], v, 1e-10));
        assert_eq!(r.pairwise[(g, h)], r.pairwise[(h, g)]);
    }
    assert_eq!(r.group_sizes, vec![7, 6, 5]);
    check_p(r.p_value, 0.4077, "energy D");
}

/// Case E: Manhattan (non-Euclidean) distance, 2 groups 11/7, location shift.
#[test]
fn energy_matches_r_manhattan_two_groups() {
    let r = energy_test(&case_e(), &labels_e(), None, 9999, 7).unwrap();
    assert!(rel_close(r.statistic, 3.176462571220279, 1e-10));
    assert!(rel_close(r.pairwise[(0, 1)], 3.1764625712202732, 1e-10));
    check_p(r.p_value, 0.2691, "energy E");
}

/// `vegan::betadisper(as.dist(D), g, type = "centroid")` + `permutest(.., 9999)`
/// + `anova()`, case D.
#[test]
fn permdisp_matches_vegan_betadisper_centroid() {
    let r = permdisp(&case_d(), &LABELS_D, None, 9999, 2026).unwrap();
    let z = [
        0.97664070240848189,
        2.0733755574343466,
        2.8647011658020243,
        1.3553812789900495,
        3.1703049862066019,
        3.2027120231699651,
        0.74274996261681703,
        1.9834667183305164,
        1.0703212001845099,
        1.7879045143782413,
        1.2027323164348771,
        2.9817473648796762,
        1.5698519700289244,
        3.7060485338952467,
        1.9215290488385239,
        0.80052007799809577,
        1.8892202802534019,
        3.3235802426357228,
    ];
    for (i, (&a, &b)) in r.distances.iter().zip(&z).enumerate() {
        assert!(rel_close(a, b, 1e-10), "z[{i}] {a} vs {b}");
    }
    let gd = [1.1025996440945365, 2.1376335175736054, 3.2157578660765269];
    for (&a, &b) in r.group_mean_distances.iter().zip(&gd) {
        assert!(rel_close(a, b, 1e-10));
    }
    assert!(rel_close(r.statistic, 43.060499085196774, 1e-10));
    assert!(rel_close(
        r.parametric_p_value,
        6.0865940014262531e-07,
        1e-8
    ));
    assert_eq!((r.df_between, r.df_within), (2, 15));
    check_p(r.p_value, 0.0001, "permdisp D");
}

/// Case E: non-Euclidean (Manhattan) distances → negative PCoA eigenvalues;
/// the closed-form centroid distance must still equal vegan's embedding result.
#[test]
fn permdisp_matches_vegan_manhattan() {
    let r = permdisp(&case_e(), &labels_e(), None, 9999, 5).unwrap();
    let z = [
        1.3364958237421973,
        1.9418134306141264,
        1.7474617164301476,
        2.0033038086204105,
        2.4509497516747922,
        2.0680184332756779,
        1.27304449287579,
        1.8056290551891536,
        1.6546568970658204,
        1.7824430059477567,
        1.8745389771587473,
        1.9840238778703432,
        2.3171575833127616,
        2.4335407672717548,
        1.4282917568506057,
        1.4073314121252154,
        1.9175219775463102,
        1.3338586837865527,
    ];
    for (i, (&a, &b)) in r.distances.iter().zip(&z).enumerate() {
        assert!(rel_close(a, b, 1e-10), "z[{i}] {a} vs {b}");
    }
    assert!(rel_close(
        r.group_mean_distances[0],
        1.9279340238488016,
        1e-10
    ));
    assert!(rel_close(
        r.group_mean_distances[1],
        1.6504010270030494,
        1e-10
    ));
    assert!(rel_close(r.statistic, 2.6777782972271038, 1e-10));
    assert!(rel_close(r.parametric_p_value, 0.121273244566742, 1e-8));
    check_p(r.p_value, 0.1214, "permdisp E");
}

/// Case F (3 strata with a strong stratum shift, group proportions differing
/// across strata): vegan `adonis2` / `permutest` with
/// `how(nperm = 9999, blocks = strata)`; energy p-value from an R loop over
/// `permute::shuffleSet` (energy itself has no strata support).
#[test]
fn stratified_tests_match_vegan_blocks() {
    let d = case_f();
    let s = strata_f();
    let pa = permanova_stratified(&d, &LABELS_F, &s, 9999, 11).unwrap();
    assert!(rel_close(pa.statistic, 1.8519715888142922, 1e-10));
    check_p(pa.p_value, 0.9938, "adonis2 blocks");
    let pu = permanova(&d, &LABELS_F, 9999, 11).unwrap();
    assert_eq!(pu.statistic, pa.statistic);
    check_p(pu.p_value, 0.1722, "adonis2 unstratified");
    let pd = permdisp(&d, &LABELS_F, Some(&s), 9999, 12).unwrap();
    assert!(rel_close(pd.statistic, 1.0932276827010043, 1e-10));
    check_p(pd.p_value, 0.1734, "permutest blocks");
    let pe = energy_test(&d, &LABELS_F, Some(&s), 9999, 13).unwrap();
    assert!(rel_close(pe.statistic, 6.3016939387121305, 1e-10));
    check_p(pe.p_value, 0.9627, "energy blocks");
}

/// Hand-computed energy statistic: 1-D samples {0, 1} and {3}:
/// M_00 = 2·1/4 = 0.5, M_11 = 0, M_01 = (3 + 2)/2 = 2.5,
/// e = (2·1/3)(5 − 0.5) = 3.
#[test]
fn energy_hand_computed() {
    let x = [0.0, 1.0, 3.0];
    let mut d = FdMatrix::zeros(3, 3);
    for i in 0..3 {
        for j in 0..3 {
            d[(i, j)] = f64::abs(x[i] - x[j]);
        }
    }
    let r = energy_test(&d, &[4, 4, 9], None, 0, 0).unwrap();
    assert!((r.statistic - 3.0).abs() < 1e-14);
    assert_eq!(r.p_value, 1.0);
}

/// Centroid distances in a Euclidean configuration equal the plain Euclidean
/// distances to the group mean (the closed form needs no eigendecomposition).
#[test]
fn permdisp_centroid_distance_is_euclidean_distance_to_mean() {
    let labels: Vec<usize> = (0..12).map(|i| i % 2).collect();
    let pts = points(&labels, 0.5, 1.0, &[0; 12], 0.0);
    let r = permdisp(&dist_matrix(&pts, false), &labels, None, 0, 0).unwrap();
    for g in 0..2 {
        let members: Vec<&[f64; 3]> = pts
            .iter()
            .zip(&labels)
            .filter(|(_, &l)| l == g)
            .map(|(p, _)| p)
            .collect();
        let mut c = [0.0; 3];
        for p in &members {
            for (ck, pk) in c.iter_mut().zip(p.iter()) {
                *ck += pk / members.len() as f64;
            }
        }
        for (i, p) in pts.iter().enumerate().filter(|(i, _)| labels[*i] == g) {
            let e = (0..3).map(|k| (p[k] - c[k]).powi(2)).sum::<f64>().sqrt();
            assert!(
                (r.distances[i] - e).abs() < 1e-12,
                "{i}: {} vs {e}",
                r.distances[i]
            );
        }
    }
}

/// Input validation for the new entry points.
#[test]
fn new_entry_points_validate_inputs() {
    let d = case_d();
    assert!(energy_test(&d, &[0; 18], None, 9, 0).is_err());
    assert!(energy_test(&d, &LABELS_D[..17], None, 9, 0).is_err());
    assert!(energy_test(&d, &LABELS_D, Some(&[0; 17]), 9, 0).is_err());
    assert!(permdisp(&d, &[0; 18], None, 9, 0).is_err());
    assert!(permdisp(&d, &LABELS_D, Some(&[0; 3]), 9, 0).is_err());
    assert!(permanova_stratified(&d, &LABELS_D, &[0; 5], 9, 0).is_err());
    assert!(energy_test(&FdMatrix::zeros(3, 4), &[0, 1, 1], None, 9, 0).is_err());
}

/// A single stratum is the unstratified scheme up to the RNG draws: the
/// statistics coincide, and the p-values agree statistically.
#[test]
fn single_stratum_equals_free_permutation_statistic() {
    let d = case_d();
    let one = [7usize; 18];
    let a = permanova_stratified(&d, &LABELS_D, &one, 1999, 3).unwrap();
    let b = permanova(&d, &LABELS_D, 1999, 3).unwrap();
    assert_eq!(a.statistic, b.statistic);
    let tol = mc_tol(b.p_value.max(0.01), 1999, 1999);
    assert!((a.p_value - b.p_value).abs() <= tol);
}

/// Type-I error under H0 with a strong stratum effect: curves are exchangeable
/// within strata but strata shift the location and group proportions differ
/// across strata. Stratified PERMANOVA, energy and PERMDISP keep the nominal
/// 5 % level (4σ binomial band); the unstratified PERMANOVA is badly inflated
/// by the confounding, which is what stratification is for.
#[test]
fn stratified_size_under_null_with_stratum_effect() {
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};
    let reps = 300;
    let strata = strata_f();
    let mut rng = StdRng::seed_from_u64(88);
    let (mut rej_a, mut rej_e, mut rej_d, mut rej_u) = (0usize, 0usize, 0usize, 0usize);
    for r in 0..reps {
        let pts: Vec<[f64; 3]> = strata
            .iter()
            .map(|&s| {
                let shift = 3.0 * s as f64;
                [
                    rng.gen::<f64>() + shift,
                    rng.gen::<f64>() * (1.0 + s as f64),
                    rng.gen::<f64>(),
                ]
            })
            .collect();
        let d = dist_matrix(&pts, false);
        let seed = 500 + r as u64;
        rej_a += usize::from(
            permanova_stratified(&d, &LABELS_F, &strata, 199, seed)
                .unwrap()
                .p_value
                <= 0.05,
        );
        rej_e += usize::from(
            energy_test(&d, &LABELS_F, Some(&strata), 199, seed)
                .unwrap()
                .p_value
                <= 0.05,
        );
        rej_d += usize::from(
            permdisp(&d, &LABELS_F, Some(&strata), 199, seed)
                .unwrap()
                .p_value
                <= 0.05,
        );
        rej_u += usize::from(permanova(&d, &LABELS_F, 199, seed).unwrap().p_value <= 0.05);
    }
    let sd = (0.05 * 0.95 / reps as f64).sqrt();
    for (name, rej) in [
        ("stratified permanova", rej_a),
        ("stratified energy", rej_e),
        ("stratified permdisp", rej_d),
    ] {
        let rate = rej as f64 / reps as f64;
        assert!((rate - 0.05).abs() <= 4.0 * sd, "{name} size {rate}");
    }
    let rate_u = rej_u as f64 / reps as f64;
    // Inflated well beyond the binomial band of a calibrated test.
    assert!(
        rate_u > 0.05 + 8.0 * sd,
        "unstratified size {rate_u} should be inflated"
    );
}

/// Case G (GH #96): Manhattan distances raised to the power 1.7 — strongly
/// non-Euclidean, 11 negative PCoA eigenvalues; 3 groups of 7/7/6.
const LABELS_G: [usize; 20] = [0, 1, 2, 2, 1, 0, 0, 1, 2, 0, 1, 2, 2, 1, 0, 0, 1, 2, 1, 0];

fn case_g() -> FdMatrix {
    let mut d = dist_matrix(&points(&LABELS_G, 0.6, 0.2, &[0; 20], 0.0), true);
    for v in d.as_mut_slice() {
        *v = v.powf(1.7);
    }
    d
}

/// Compare a median-type PERMDISP result with vegan 2.7.8
/// `betadisper(as.dist(D), factor(g), type = "median")` + `permutest(.., 9999)`
/// + `anova()` (script `.planning/quick/261216-gu6-…/golden_permdisp_median.R`).
fn check_median_golden(
    r: &super::PermdispResult,
    z: &[f64],
    gd: &[f64],
    f: f64,
    param_p: f64,
    perm_p: f64,
    what: &str,
) {
    assert_eq!(r.distances.len(), z.len());
    for (i, (&a, &b)) in r.distances.iter().zip(z).enumerate() {
        assert!(rel_close(a, b, 1e-8), "{what} z[{i}] {a} vs {b}");
    }
    for (&a, &b) in r.group_mean_distances.iter().zip(gd) {
        assert!(rel_close(a, b, 1e-8), "{what} group {a} vs {b}");
    }
    assert!(
        rel_close(r.statistic, f, 1e-8),
        "{what} F {} vs {f}",
        r.statistic
    );
    assert!(
        rel_close(r.parametric_p_value, param_p, 1e-8),
        "{what} param p {} vs {param_p}",
        r.parametric_p_value
    );
    check_p(r.p_value, perm_p, what);
}

/// vegan `betadisper(type = "median")`, case D: Euclidean, 3 unbalanced groups (no negative eigenvalues).
#[test]
fn permdisp_median_matches_vegan_case_d() {
    let r = permdisp_with(&case_d(), &LABELS_D, None, 9999, 96, PermdispType::Median).unwrap();
    let z = [
        0.85647327802915207,
        2.0501804539818109,
        2.772171118482389,
        1.3789241415695319,
        3.4441135612762892,
        3.1166146694638979,
        0.74983083816378504,
        1.8778671659494308,
        1.0094842781486655,
        1.5886420871195943,
        1.2106770354355199,
        3.1002629417079093,
        1.6869023668112435,
        3.8487366479219127,
        1.9472214095123854,
        0.787447211146026,
        1.8232218631309387,
        3.2305591971476666,
    ];
    let gd = [1.0971055927577034, 2.121874423495075, 3.2136689149447553];
    check_median_golden(
        &r,
        &z,
        &gd,
        27.698516412262286,
        9.2050634210057712e-06,
        0.0001,
        "median D",
    );
}

/// vegan `betadisper(type = "median")`, case E: Manhattan, 8 positive / 9 negative PCoA axes.
#[test]
fn permdisp_median_matches_vegan_case_e() {
    let r = permdisp_with(&case_e(), &labels_e(), None, 9999, 97, PermdispType::Median).unwrap();
    let z = [
        1.0782773798178289,
        1.9169639596108043,
        1.808876539782621,
        2.0590495356261087,
        2.4955685429883649,
        2.2597989559594485,
        1.2728808237044367,
        1.7567424939058105,
        1.4581958873819252,
        1.677888114137466,
        1.8446823806409691,
        2.1554365294807072,
        2.4463949564232608,
        2.570977457041117,
        1.5994007635410956,
        1.3212090397603404,
        1.7729121622557469,
        1.0749254458889317,
    ];
    let gd = [1.9213881332813114, 1.6335587859789369];
    check_median_golden(
        &r,
        &z,
        &gd,
        1.7240523029007073,
        0.20769314395019911,
        0.20710000000000001,
        "median E",
    );
}

/// vegan `betadisper(type = "median")`, case G: Manhattan^1.7, 8 positive / 11 negative PCoA axes.
#[test]
fn permdisp_median_matches_vegan_case_g() {
    let r = permdisp_with(&case_g(), &LABELS_G, None, 9999, 98, PermdispType::Median).unwrap();
    let z = [
        2.4639470062384752,
        4.2229116908590258,
        10.028280374680595,
        12.491500306399477,
        18.816519424457248,
        3.2707017946877399,
        0.57699549918747417,
        3.1069088765791579,
        15.465407664147008,
        4.4487895970174502,
        14.943379133061423,
        16.106078794069038,
        19.000237278096268,
        14.235794175289644,
        2.4881524682777862,
        2.9872821077910596,
        9.8979677974802431,
        15.714855237890948,
        4.2164712650479839,
        3.9867887210198525,
    ];
    let gd = [2.8889510277456911, 9.9199931946821032, 14.801059942547223];
    check_median_golden(
        &r,
        &z,
        &gd,
        13.627393959908092,
        0.00029386887411193537,
        0.00029999999999999997,
        "median G",
    );
}

/// `permdisp_with(.., Centroid)` is `permdisp` bit for bit.
#[test]
fn permdisp_with_centroid_is_permdisp() {
    for (d, l) in [(case_d(), LABELS_D.to_vec()), (case_e(), labels_e())] {
        let a = permdisp(&d, &l, None, 199, 3).unwrap();
        let b = permdisp_with(&d, &l, None, 199, 3, PermdispType::Centroid).unwrap();
        assert_eq!(a, b);
    }
    assert_eq!(PermdispType::default(), PermdispType::Centroid);
}

/// Euclidean configuration: the vegan-style (BFGS, reltol √ε) median distance
/// is close to the distance to the exact spatial median (Weiszfeld to
/// convergence on the raw points), and the median type is invariant to a
/// relabelling of the groups.
#[test]
fn permdisp_median_close_to_exact_spatial_median() {
    let labels: Vec<usize> = (0..14).map(|i| i % 2).collect();
    let pts = points(&labels, 0.7, 1.0, &[0; 14], 0.0);
    let d = dist_matrix(&pts, false);
    let r = permdisp_with(&d, &labels, None, 0, 0, PermdispType::Median).unwrap();
    for g in 0..2 {
        let members: Vec<[f64; 3]> = pts
            .iter()
            .zip(&labels)
            .filter(|(_, &l)| l == g)
            .map(|(p, _)| *p)
            .collect();
        let mut m = [0.0; 3];
        for p in &members {
            for (mk, pk) in m.iter_mut().zip(p) {
                *mk += pk / members.len() as f64;
            }
        }
        for _ in 0..10_000 {
            let (mut num, mut den) = ([0.0; 3], 0.0);
            for p in &members {
                let w = 1.0 / (0..3).map(|k| (p[k] - m[k]).powi(2)).sum::<f64>().sqrt();
                for k in 0..3 {
                    num[k] += w * p[k];
                }
                den += w;
            }
            m = [num[0] / den, num[1] / den, num[2] / den];
        }
        for (i, p) in pts.iter().enumerate().filter(|(i, _)| labels[*i] == g) {
            let e = (0..3).map(|k| (p[k] - m[k]).powi(2)).sum::<f64>().sqrt();
            assert!(
                (r.distances[i] - e).abs() < 1e-3,
                "{i}: {} vs {e}",
                r.distances[i]
            );
        }
    }
    let swapped: Vec<usize> = labels.iter().map(|&l| 7 * (1 - l)).collect();
    let s = permdisp_with(&d, &swapped, None, 0, 0, PermdispType::Median).unwrap();
    assert_eq!(s.distances, r.distances);
    assert!(permdisp_with(&d, &[0; 14], None, 9, 0, PermdispType::Median).is_err());
}

/// vegan 2.7.8 `betadisper(as.dist(D), factor(g), type = , bias.adjust = TRUE)` +
/// `permutest(.., 9999)` + `anova()` (GH #105; script
/// `.planning/quick/261217-3md-…/golden_permdisp_bias_adjust.R`, output next to it).
fn bias_adjusted(
    d: &FdMatrix,
    l: &[usize],
    kind: PermdispType,
    seed: u64,
) -> super::PermdispResult {
    let cfg = PermdispConfig {
        kind,
        bias_adjust: true,
    };
    permdisp_with_config(d, l, None, 9999, seed, &cfg).unwrap()
}

/// vegan `betadisper(type = "centroid", bias.adjust = TRUE)`, case D.
#[test]
fn permdisp_bias_adjust_matches_vegan_centroid_case_d() {
    let r = bias_adjusted(&case_d(), &LABELS_D, PermdispType::Centroid, 1051);
    let z = [
        1.0548925246367147,
        2.2712691259732796,
        3.2028332709781111,
        1.4639791027684854,
        3.4728951102329204,
        3.5807408980819617,
        0.80226165191195387,
        2.1727789273807385,
        1.1560790270674168,
        1.9585512663805646,
        1.2990993787349783,
        3.3336948998009128,
        1.6956339254403681,
        4.1434882248516027,
        2.1049296099006112,
        0.86466050822914908,
        2.06953712718204,
        3.7158756756043605,
    ];
    let gd = [1.1909437312555808, 2.3416601945083588, 3.5953265938633896];
    check_median_golden(
        &r,
        &z,
        &gd,
        46.295203679088715,
        3.8228107985117547e-07,
        0.0001,
        "bias-adjusted centroid D",
    );
}

/// vegan `betadisper(type = "centroid", bias.adjust = TRUE)`, case E.
#[test]
fn permdisp_bias_adjust_matches_vegan_centroid_case_e() {
    let r = bias_adjusted(&case_e(), &labels_e(), PermdispType::Centroid, 1052);
    let z = [
        1.4435804796963663,
        2.0365911075237326,
        1.8874743774297522,
        2.1010827600540507,
        2.5705777859769579,
        2.2337152042645578,
        1.3351803282424122,
        1.8937597295954953,
        1.7872337157859548,
        1.8694419959970094,
        1.96603306548392,
        2.1429907153212202,
        2.4302553759829895,
        2.5523190890973964,
        1.5427314196370308,
        1.4760216373447201,
        2.0111140166112969,
        1.4407320429900423,
    ];
    let gd = [2.0220342629009074, 1.782636850732132];
    check_median_golden(
        &r,
        &z,
        &gd,
        1.7815140284976481,
        0.20064711477390185,
        0.2006,
        "bias-adjusted centroid E",
    );
}

/// vegan `betadisper(type = "centroid", bias.adjust = TRUE)`, case G.
#[test]
fn permdisp_bias_adjust_matches_vegan_centroid_case_g() {
    let r = bias_adjusted(&case_g(), &LABELS_G, PermdispType::Centroid, 1053);
    let z = [
        2.6000041608655615,
        8.4898938852540518,
        12.794195823626962,
        15.03845854612814,
        16.574720470629135,
        3.7306730847540095,
        1.1862702370587908,
        8.1370704141057661,
        16.108113447839216,
        4.4469748837227696,
        11.690271961030156,
        16.60964648341503,
        19.686668005331761,
        15.446908020379361,
        2.6809167983194055,
        2.7983458531669747,
        9.9902425240511885,
        17.563802882758832,
        8.482588429189498,
        4.6665418527948104,
    ];
    let gd = [3.1585324100974748, 11.258813672091309, 16.300147531516657];
    check_median_golden(
        &r,
        &z,
        &gd,
        45.138641730151271,
        1.5830688661687453e-07,
        0.0001,
        "bias-adjusted centroid G",
    );
}

/// vegan `betadisper(type = "median", bias.adjust = TRUE)`, case D.
#[test]
fn permdisp_bias_adjust_matches_vegan_median_case_d() {
    let r = bias_adjusted(&case_d(), &LABELS_D, PermdispType::Median, 1054);
    let z = [
        0.92509687167038612,
        2.24586016320404,
        3.0993815330941228,
        1.4894083007144647,
        3.7728373762409491,
        3.4844811302971572,
        0.8099098716348867,
        2.0571004135776008,
        1.090367640966823,
        1.7402702138349782,
        1.307680656029125,
        3.4661993428911768,
        1.8220628038056952,
        4.3030183861240356,
        2.133074180893876,
        0.8505401981869698,
        1.9972394835468232,
        3.6118749850796639,
    ];
    let gd = [1.1850094775726214, 2.3243969718830444, 3.5929910754972312];
    check_median_golden(
        &r,
        &z,
        &gd,
        29.771712126146483,
        5.9925877490387038e-06,
        0.0001,
        "bias-adjusted median D",
    );
}

/// vegan `betadisper(type = "median", bias.adjust = TRUE)`, case E.
#[test]
fn permdisp_bias_adjust_matches_vegan_median_case_e() {
    let r = bias_adjusted(&case_e(), &labels_e(), PermdispType::Median, 1055);
    let z = [
        1.1646726832596657,
        2.010528762463101,
        1.9538099682940697,
        2.1595493717853045,
        2.6173743691012907,
        2.440861844017665,
        1.3350086705673241,
        1.8424870715649126,
        1.5750315722678347,
        1.7597839003469036,
        1.9347192028798281,
        2.328137539906769,
        2.5658006764155483,
        2.6964639053907193,
        1.7275502702242309,
        1.3856957311830347,
        1.8594459628023028,
        1.1610521808211027,
    ];
    let gd = [2.0151688749545702, 1.7644451512559054];
    check_median_golden(
        &r,
        &z,
        &gd,
        1.1604478542197931,
        0.29734728559865831,
        0.28960000000000002,
        "bias-adjusted median E",
    );
}

/// vegan `betadisper(type = "median", bias.adjust = TRUE)`, case G.
#[test]
fn permdisp_bias_adjust_matches_vegan_median_case_g() {
    let r = bias_adjusted(&case_g(), &LABELS_G, PermdispType::Median, 1056);
    let z = [
        2.6613669403416491,
        4.5612659434554077,
        10.985430748397841,
        13.683752989795375,
        20.324163872743689,
        3.5327617055314113,
        0.6232263690637373,
        3.3558451337818656,
        16.941505277333192,
        4.8052419666740827,
        16.140694219894989,
        17.643325336934428,
        20.813717110327765,
        15.376415114326194,
        2.6875118275019707,
        3.2266334555978564,
        10.691027122776772,
        17.214761403442171,
        4.5543094885106248,
        4.3062239867111298,
    ];
    let gd = [3.1204237502031198, 10.71481727078422, 16.213748811038464];
    check_median_golden(
        &r,
        &z,
        &gd,
        13.996334718881906,
        0.00025533530269412962,
        0.00029999999999999997,
        "bias-adjusted median G",
    );
}

/// Default `PermdispConfig` is `permdisp`; `bias_adjust = false` is
/// `permdisp_with`; `bias_adjust = true` scales every distance by exactly
/// `√(n_g/(n_g − 1))` and leaves the parametric F of the scaled distances.
#[test]
fn permdisp_with_config_consistency() {
    let (d, l) = (case_d(), LABELS_D.to_vec());
    assert_eq!(
        permdisp_with_config(&d, &l, None, 199, 3, &PermdispConfig::default()).unwrap(),
        permdisp(&d, &l, None, 199, 3).unwrap()
    );
    let mut sizes = [0usize; 3];
    for &g in &l {
        sizes[g] += 1;
    }
    for kind in [PermdispType::Centroid, PermdispType::Median] {
        let mut cfg = PermdispConfig {
            kind,
            bias_adjust: false,
        };
        let raw = permdisp_with_config(&d, &l, None, 199, 3, &cfg).unwrap();
        assert_eq!(raw, permdisp_with(&d, &l, None, 199, 3, kind).unwrap());
        cfg.bias_adjust = true;
        let adj = permdisp_with_config(&d, &l, None, 199, 3, &cfg).unwrap();
        for ((&a, &r), &g) in adj.distances.iter().zip(&raw.distances).zip(&l) {
            let ng = sizes[g] as f64;
            assert!(rel_close(a, r * (ng / (ng - 1.0)).sqrt(), 1e-15));
        }
        // Unbalanced groups: the adjustment changes the statistic.
        assert!((adj.statistic - raw.statistic).abs() > 1e-6);
    }
}

#[test]
fn permdisp_bias_adjust_rejects_singleton_group() {
    let d = case_d();
    let mut l = LABELS_D.to_vec();
    l[5] = 7; // a group with one observation
    let mut cfg = PermdispConfig {
        bias_adjust: true,
        ..PermdispConfig::default()
    };
    let e = permdisp_with_config(&d, &l, None, 9, 1, &cfg).unwrap_err();
    match e {
        crate::error::FdarError::InvalidParameter { parameter, message } => {
            assert_eq!(parameter, "bias_adjust");
            assert!(message.contains("group 7"), "{message}");
        }
        other => panic!("unexpected error {other:?}"),
    }
    // Without the adjustment the singleton group is accepted, as before.
    cfg.bias_adjust = false;
    assert!(permdisp_with_config(&d, &l, None, 9, 1, &cfg).is_ok());
}
