//! Fragmented / sparse (`NaN`-coded) training and calibration curves for the partial
//! conformal procedures (GH #99, [`PartialReferenceMissing::ObservedSupport`]).
//!
//! Only reached when a reference curve actually contains a missing value; complete
//! data always take the unchanged code paths of the parent module. See the parent
//! module docs for the validity argument.

use super::*;

// ─── Validation and completion ──────────────────────────────────────────────

/// `ObservedSupport` input check: only `NaN` marks a missing value, and every curve
/// must observe at least `max(3, ⌈min_reference_observed · m⌉)` grid points.
pub(super) fn validate_reference_support(
    data: &FdMatrix,
    config: &PartialConformalConfig,
) -> Result<(), FdarError> {
    let (n, m) = data.shape();
    if let Some(p) = data.as_slice().iter().position(|v| v.is_infinite()) {
        return Err(FdarError::InvalidParameter {
            parameter: "data",
            message: format!(
                "infinite value at curve {}, grid point {} (only NaN marks an unobserved value)",
                p % n,
                p / n
            ),
        });
    }
    let need = min_observed(m, config.min_reference_observed);
    for i in 0..n {
        let c = (0..m).filter(|&j| data[(i, j)].is_finite()).count();
        if c < need {
            return Err(FdarError::InvalidParameter {
                parameter: "data",
                message: format!(
                    "curve {i} observes only {c} of {m} grid points; reference curves need at \
                     least {need} (min_reference_observed = {}, and at least 3)",
                    config.min_reference_observed
                ),
            });
        }
    }
    Ok(())
}

/// `max(3, ⌈f · m⌉)` (capped at `m`).
fn min_observed(m: usize, f: f64) -> usize {
    ((f * m as f64 - 1e-9).ceil() as usize).max(3).min(m)
}

/// Linear interpolation between the observed (finite) values, constant beyond the
/// first / last observed point. Observed values are kept bitwise.
pub(super) fn complete_row(row: &[f64], argvals: &[f64]) -> Vec<f64> {
    let obs: Vec<usize> = (0..row.len()).filter(|&j| row[j].is_finite()).collect();
    let (first, last) = (obs[0], obs[obs.len() - 1]);
    let mut out = row.to_vec();
    let mut next = 0; // index into `obs` of the first observed point >= j
    for (j, v) in out.iter_mut().enumerate() {
        while obs[next] < j && next + 1 < obs.len() {
            next += 1;
        }
        if row[j].is_finite() {
            continue;
        }
        *v = if j < first {
            row[first]
        } else if j > last {
            row[last]
        } else {
            let (a, b) = (obs[next - 1], obs[next]);
            let w = (argvals[j] - argvals[a]) / (argvals[b] - argvals[a]);
            (1.0 - w) * row[a] + w * row[b]
        };
    }
    out
}

fn complete_rows(data: &FdMatrix, argvals: &[f64]) -> FdMatrix {
    let (n, m) = data.shape();
    let mut out = FdMatrix::zeros(n, m);
    for i in 0..n {
        let r = complete_row(&data.row(i), argvals);
        for j in 0..m {
            out[(i, j)] = r[j];
        }
    }
    out
}

/// Response support of a registered curve: grid points `t` whose aligned value
/// `f(γ(t))` (computed by [`crate::helpers::linear_interp`], as in the registration)
/// only uses observed grid values. Mirrors the index logic of `linear_interp`.
pub(super) fn response_support(argvals: &[f64], observed: &[bool], gamma: &[f64]) -> Vec<bool> {
    let last = argvals.len() - 1;
    gamma
        .iter()
        .map(|&g| {
            if g <= argvals[0] {
                return observed[0];
            }
            if g >= argvals[last] {
                return observed[last];
            }
            match argvals
                .binary_search_by(|v| v.partial_cmp(&g).unwrap_or(std::cmp::Ordering::Equal))
            {
                Ok(i) => observed[i],
                Err(i) => observed[i - 1] && observed[i],
            }
        })
        .collect()
}

// ─── Fitting ────────────────────────────────────────────────────────────────

/// [`partial_conformal_fit`] for data with missing values (already validated).
pub(super) fn fit_fragmented(
    data: &FdMatrix,
    argvals: &[f64],
    config: &PartialConformalConfig,
) -> Result<PartialConformalModel, FdarError> {
    let completed = complete_rows(data, argvals);
    let (train_idx, cal_idx) = conformal_split(data.nrows(), config.cal_fraction, config.seed);
    let train = select_rows(&completed, &train_idx);
    let km = try_karcher_mean(
        &train,
        argvals,
        config.karcher_max_iter,
        config.karcher_tol,
        config.lambda,
    )?;
    let mut model = register_fragmented(data, &completed, &cal_idx, argvals, km.mean, config)?;
    model.training_indices = train_idx;
    model.training_sd = Some(pointwise_sd(&km.aligned_data));
    model.training_data = train;
    model.training_aligned = km.aligned_data;
    Ok(model)
}

/// [`partial_conformal_fit_with_template`] for calibration curves with missing values.
pub(super) fn fit_with_template_fragmented(
    calibration: &FdMatrix,
    argvals: &[f64],
    template: &[f64],
    config: &PartialConformalConfig,
) -> Result<PartialConformalModel, FdarError> {
    let completed = complete_rows(calibration, argvals);
    let idx: Vec<usize> = (0..calibration.nrows()).collect();
    register_fragmented(
        calibration,
        &completed,
        &idx,
        argvals,
        template.to_vec(),
        config,
    )
}

/// Register the completed calibration rows `idx`, mask the aligned curves outside
/// their response support and split off the (completed) tuning set.
fn register_fragmented(
    raw: &FdMatrix,
    completed: &FdMatrix,
    idx: &[usize],
    argvals: &[f64],
    template: Vec<f64>,
    config: &PartialConformalConfig,
) -> Result<PartialConformalModel, FdarError> {
    let m = argvals.len();
    let mut full = register_calibration(
        select_rows(completed, idx),
        argvals,
        template,
        config.lambda,
    );
    full.calibration_indices = idx.to_vec();
    let mut model = full.clone();
    model.calibration_data = select_rows(raw, idx);
    for (r, &i) in idx.iter().enumerate() {
        let observed: Vec<bool> = (0..m).map(|j| raw[(i, j)].is_finite()).collect();
        let support = response_support(argvals, &observed, &full.calibration_gammas.row(r));
        for (j, &inside) in support.iter().enumerate() {
            if !inside {
                model.calibration_aligned[(r, j)] = f64::NAN;
            }
        }
    }
    if let Some(f) = config.tuning_fraction {
        split_tuning(&mut model, f, config.seed)?;
        split_tuning(&mut full, f, config.seed)?;
        // Bandwidth tuning / tuning residual scales only need *some* function of the
        // tuning curves: use the complete versions.
        model.tuning_data = full.tuning_data;
        model.tuning_aligned = full.tuning_aligned;
    }
    Ok(model)
}

// ─── Prediction ─────────────────────────────────────────────────────────────

/// Prediction when some calibration curve has missing values (already validated).
pub(super) fn predict_fragmented(
    model: &PartialConformalModel,
    obs: &PartialObservation,
    values: &[f64],
    config: &PartialConformalConfig,
) -> Result<PartialConformalPrediction, FdarError> {
    let argvals = &model.argvals;
    let n2 = model.calibration_data.nrows();
    let compat: Vec<usize> = (0..n2)
        .filter(|&i| {
            extract_observed(obs, argvals, &model.calibration_data.row(i))
                .iter()
                .all(|v| v.is_finite())
        })
        .collect();
    let nc = compat.len();
    let k = rank_threshold(nc, config.alpha).map_err(|_| FdarError::InvalidParameter {
        parameter: "calibration",
        message: format!(
            "only {nc} of {n2} calibration curves are observed on the new curve's observation \
             pattern; alpha = {} needs at least {}",
            config.alpha,
            ((1.0 / config.alpha).ceil() as usize).saturating_sub(1)
        ),
    })?;
    let sub = restrict_calibration(model, &compat);
    let sigma = band_sigma(model, config, obs)?;
    let preds = augmented_predictors(&sub.calibration_data, argvals, obs, Some(values));
    let dist = pattern_distances(obs, argvals, &preds, config);
    let (h, bandwidth_selection) = choose_bandwidth(&sub, obs, config, &dist, &sigma)?;
    let nw = NwWeights::new(&dist, nc, h);
    let kernel = MaskedKernel::new(&dist, nc, h);
    let amp = match config.band {
        PartialAmplitudeBand::Simultaneous => {
            masked_simultaneous(&sub.calibration_aligned, &kernel, k, &sigma)
        }
        _ => masked_pointwise(&sub.calibration_aligned, &kernel, config.alpha),
    };
    let state = phase_state(&sub, &nw, k);
    let mut weights = vec![0.0; n2];
    for (r, &i) in compat.iter().enumerate() {
        weights[i] = nw.test[r];
    }
    let core = PredictionCore {
        bandwidth: h,
        bandwidth_selection,
        weights,
        n_used: nc,
        amp,
        state,
    };
    finish_prediction(model, obs, values, config, core)
}

/// The model restricted to the calibration rows `keep`.
fn restrict_calibration(model: &PartialConformalModel, keep: &[usize]) -> PartialConformalModel {
    let mut sub = model.clone();
    sub.calibration_indices = keep.iter().map(|&i| model.calibration_indices[i]).collect();
    sub.calibration_data = select_rows(&model.calibration_data, keep);
    sub.calibration_gammas = select_rows(&model.calibration_gammas, keep);
    sub.calibration_aligned = select_rows(&model.calibration_aligned, keep);
    sub
}

/// Gaussian kernel rows (self entry zeroed) of the `n_c` calibration points and the
/// new point (last row / column).
pub(super) struct MaskedKernel {
    rows: Vec<Vec<f64>>,
    nc: usize,
}

/// Leave-self-out fit of a calibration point at one grid point.
struct InCase {
    /// `Y_i − (1 − b) m_i` (new point in the fitting set).
    a_in: f64,
    /// Weight of the new point.
    b: f64,
    /// `Y_i − m_i` (new point not in the fitting set).
    a_out: f64,
}

impl MaskedKernel {
    pub(super) fn new(dist: &[f64], nc: usize, h: f64) -> Self {
        let np = nc + 1;
        let rows = (0..np)
            .map(|i| kernel_row(&dist[i * np..(i + 1) * np], i, h))
            .collect();
        Self { rows, nc }
    }

    /// NW fit of the new point over the calibration points `support` (`NaN` if empty or
    /// all weights underflow).
    fn center(&self, resp: &FdMatrix, support: &[usize], j: usize) -> f64 {
        let row = &self.rows[self.nc];
        let s: f64 = support.iter().map(|&l| row[l]).sum();
        if support.is_empty() || s <= 0.0 {
            return f64::NAN;
        }
        support.iter().map(|&l| row[l] / s * resp[(l, j)]).sum()
    }

    /// Fit of calibration point `i` over `support \ {i}` (± the new point); `None` if
    /// those weights are all zero (the new point then gets weight 1).
    fn fit(&self, resp: &FdMatrix, support: &[usize], i: usize, j: usize) -> Option<InCase> {
        let row = &self.rows[i];
        let s: f64 = support.iter().map(|&l| row[l]).sum();
        if s <= 0.0 {
            return None;
        }
        let b = row[self.nc] / (s + row[self.nc]);
        let mi: f64 = support.iter().map(|&l| row[l] / s * resp[(l, j)]).sum();
        let y = resp[(i, j)];
        Some(InCase {
            a_in: y - (1.0 - b) * mi,
            b,
            a_out: y - mi,
        })
    }
}

/// Calibration rows with a response at each grid point.
fn supports(resp: &FdMatrix) -> Vec<Vec<usize>> {
    let (n, m) = resp.shape();
    (0..m)
        .map(|j| (0..n).filter(|&l| resp[(l, j)].is_finite()).collect())
        .collect()
}

/// Pointwise full-conformal intervals with the calibration points that have a
/// response at `t`: `k_t = ⌈(1 − α)(n_t + 1)⌉`, infinite when `k_t > n_t`.
pub(super) fn masked_pointwise(resp: &FdMatrix, kernel: &MaskedKernel, alpha: f64) -> AmpSets {
    let m = resp.ncols();
    let sup = supports(resp);
    let mut center = vec![f64::NAN; m];
    let mut lower = vec![f64::NEG_INFINITY; m];
    let mut upper = vec![f64::INFINITY; m];
    for j in 0..m {
        let s = &sup[j];
        let c = kernel.center(resp, s, j);
        center[j] = c;
        let nt = s.len();
        let kt = (((nt + 1) as f64 * (1.0 - alpha) - 1e-12).ceil() as usize).max(1);
        if nt == 0 || kt > nt || !c.is_finite() {
            continue;
        }
        let (a, b): (Vec<f64>, Vec<f64>) = s
            .iter()
            .map(|&i| match kernel.fit(resp, s, i, j) {
                Some(f) => (f.a_in, f.b),
                None => (resp[(i, j)], 1.0),
            })
            .unzip();
        let (lo, hi) = affine_conformal_interval(&a, &b, c, kt);
        lower[j] = lo;
        upper[j] = hi;
    }
    AmpSets {
        center,
        lower,
        upper,
        radius: None,
    }
}

/// Bound `R_i` with `S_i ≤ max(A_out, A_in + b_max S_new)` for calibration point `i`
/// (`∞` when a fit can put weight 1 on the new point).
fn masked_bound(
    resp: &FdMatrix,
    kernel: &MaskedKernel,
    sup: &[Vec<usize>],
    center: &[f64],
    sigma: &[f64],
    i: usize,
) -> f64 {
    let (mut a_out, mut a_in, mut b_max) = (0.0_f64, 0.0_f64, 0.0_f64);
    for j in (0..resp.ncols()).filter(|&j| resp[(i, j)].is_finite()) {
        let fit = match kernel.fit(resp, &sup[j], i, j) {
            Some(f) if center[j].is_finite() => f,
            _ => return f64::INFINITY,
        };
        a_out = a_out.max(fit.a_out.abs() / sigma[j]);
        a_in = a_in.max((fit.a_in - fit.b * center[j]).abs() / sigma[j]);
        b_max = b_max.max(fit.b);
    }
    if b_max < 1.0 {
        a_out.max(a_in / (1.0 - b_max))
    } else {
        f64::INFINITY
    }
}

/// Simultaneous band `ĉ ± R σ` for the score `sup_{t ∈ D_i} |Y_i − Ŷ_{−i}| / σ`, valid
/// whatever the new curve's (unknown) response support is.
pub(super) fn masked_simultaneous(
    resp: &FdMatrix,
    kernel: &MaskedKernel,
    k: usize,
    sigma: &[f64],
) -> AmpSets {
    let (nc, m) = resp.shape();
    let sup = supports(resp);
    let center: Vec<f64> = (0..m).map(|j| kernel.center(resp, &sup[j], j)).collect();
    let mut bound: Vec<f64> = (0..nc)
        .map(|i| masked_bound(resp, kernel, &sup, &center, sigma, i))
        .collect();
    crate::helpers::sort_nan_safe(&mut bound);
    let r = bound[k - 1];
    let edge = |sign: f64| -> Vec<f64> {
        center
            .iter()
            .zip(sigma)
            .map(|(c, s)| {
                if c.is_finite() {
                    c + sign * r * s
                } else {
                    sign * f64::INFINITY
                }
            })
            .collect()
    };
    AmpSets {
        lower: edge(-1.0),
        upper: edge(1.0),
        center,
        radius: Some(r),
    }
}
