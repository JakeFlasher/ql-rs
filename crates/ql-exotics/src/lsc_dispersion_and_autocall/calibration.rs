//! Dual Gyöngy Markovian-Projection Calibrators for Multi-Asset Local-Stochastic Correlation (`LSC`):
//!
//! 1. [`LangnauQuantileLcCalibrator`]: Deterministic `<T: Real>` comonotonic marginal-CDF quantile
//!    matching $\sum_i \omega_i S_i^*(p_K) = K$ via 1D Brent + Newton + [`ql_ad::try_ift_lift_1d`],
//!    solving noise-free $\lambda_{\mathrm{LC}}(t_m, K_g)$ with exact
//!    [`ql_ad::IftSystemSensitivity`] market-quote pullbacks.
//! 2. [`GuyonParticleLscCalibrator`]: McKean–Vlasov particle calibration ($\xi_\rho \ge 0$) using
//!    scale-free normalized Nadaraya–Watson quartic-biweight conditional expectations on $I_t$ with
//!    $C^2$ PCHIP strike interpolation, jointly matching constituent surfaces, index surface, and
//!    dispersion / correlation skew.

use super::{
    C2PchipSlice, LscCalibratedModel, LscCalibrationQuoteLayout, LscExoticError,
    LscLocalCorrelationGrid, LscMarketSpec, LscSmileSurface, MAX_LSC_PARTICLES, MAX_LSC_STEPS,
    MAX_LSC_STRIKES, check_dim, fill_path_step_normals, smooth_jacobi_clamp,
};
use nalgebra::DMatrix;
use ql_ad::{IftSystemSensitivity, Real, TapeScope, TapeVar, try_ift_lift_1d};
use ql_math::{PhiloxRng, brent_solve, scaled_math::log_ratio};
use ql_vol::implied_black_vol;

const QUANTILE_Z_ABS_MAX: f64 = 6.2;
/// Maximum dense IFT matrix storage across the returned model and calibration report.
/// Disable `compute_ift_sensitivity` to fit larger grids without building these matrices.
pub const MAX_LSC_IFT_BYTES: usize = 256 * 1024 * 1024;

/// Configuration for [`LangnauQuantileLcCalibrator`].
#[derive(Clone, Debug, PartialEq)]
pub struct LangnauCalibrationConfig {
    /// Strictly increasing positive calibration expiries $0 < t_1 < \dots < t_M$.
    pub expiries: Vec<f64>,
    /// Per-expiry strictly increasing positive index strikes `strike_grid[m][g]`.
    pub strike_grid: Vec<Vec<f64>>,
    /// Primal root tolerance for 1D Brent + Newton quantile matching (default `1e-13`).
    pub root_tol: f64,
    /// Maximum Brent iterations per 1D quantile inversion (default `128`).
    pub max_iter: usize,
    /// Whether to assemble exact [`IftSystemSensitivity`] quote pullbacks (default `true`).
    /// The dense Jacobians and LU factors are subject to [`MAX_LSC_IFT_BYTES`].
    pub compute_ift_sensitivity: bool,
}

impl LangnauCalibrationConfig {
    /// Builds a calibration grid from expiries and shared log-forward moneyness nodes
    /// $y_g = \ln(K_{m,g} / F_I(t_m))$.
    pub fn from_log_moneyness_grid<T: Real>(
        market: &LscMarketSpec<T>,
        expiries: Vec<f64>,
        log_moneyness: &[f64],
    ) -> Result<Self, LscExoticError> {
        if expiries.is_empty() || log_moneyness.is_empty() {
            return Err(LscExoticError::InvalidInput(
                "Langnau calibration requires non-empty expiries and log_moneyness".into(),
            ));
        }
        if expiries.iter().any(|&t| !t.is_finite() || t <= 0.0)
            || expiries.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(LscExoticError::InvalidInput(
                "Langnau calibration expiries must be finite, positive, and strictly increasing"
                    .into(),
            ));
        }
        if log_moneyness.iter().any(|y| !y.is_finite())
            || log_moneyness.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(LscExoticError::InvalidInput(
                "log_moneyness nodes must be finite and strictly increasing".into(),
            ));
        }
        if expiries.len() > MAX_LSC_STEPS || log_moneyness.len() > MAX_LSC_STRIKES {
            return Err(LscExoticError::WorkLimitExceeded(
                "Langnau grid exceeds time or strike limit".into(),
            ));
        }
        TapeScope::probe(|| market.validate().map(drop))?;
        let market_f64 = market.to_f64();
        let mut strike_grid = Vec::with_capacity(expiries.len());
        for &t in &expiries {
            let fwd = market_f64.index_forward(t);
            if !fwd.is_finite() || fwd <= 0.0 {
                return Err(LscExoticError::InvalidInput(format!(
                    "Langnau calibration requires finite positive index forward at t={t}"
                )));
            }
            strike_grid.push(log_moneyness.iter().map(|&y| fwd * y.exp()).collect());
        }
        let config = Self {
            expiries,
            strike_grid,
            root_tol: 1e-13,
            max_iter: 128,
            compute_ift_sensitivity: true,
        };
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<(), LscExoticError> {
        let m = self.expiries.len();
        if m == 0 {
            return Err(LscExoticError::InvalidInput(
                "Langnau calibration requires at least one expiry".into(),
            ));
        }
        if m > MAX_LSC_STEPS {
            return Err(LscExoticError::WorkLimitExceeded(format!(
                "Langnau calibration expiries {m} exceed MAX_LSC_STEPS ({MAX_LSC_STEPS})"
            )));
        }
        check_dim(m, self.strike_grid.len(), "Langnau strike_grid")?;
        if self.expiries.iter().any(|&t| !t.is_finite() || t <= 0.0)
            || self.expiries.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(LscExoticError::InvalidInput(
                "Langnau expiries must be finite, positive, and strictly increasing".into(),
            ));
        }
        if !self.root_tol.is_finite() || self.root_tol <= 0.0 || self.max_iter < 8 {
            return Err(LscExoticError::InvalidInput(
                "Langnau root_tol must be positive finite and max_iter >= 8".into(),
            ));
        }
        for (k, ks) in self.strike_grid.iter().enumerate() {
            if ks.is_empty() {
                return Err(LscExoticError::InvalidInput(format!(
                    "Langnau strike slice {k} cannot be empty"
                )));
            }
            if ks.len() > MAX_LSC_STRIKES {
                return Err(LscExoticError::WorkLimitExceeded(format!(
                    "Langnau strike slice {k} size {} exceeds MAX_LSC_STRIKES ({MAX_LSC_STRIKES})",
                    ks.len()
                )));
            }
            if ks.iter().any(|&s| !s.is_finite() || s <= 0.0) || ks.windows(2).any(|w| w[1] <= w[0])
            {
                return Err(LscExoticError::InvalidInput(format!(
                    "Langnau strike slice {k} must be finite, positive, and strictly increasing"
                )));
            }
        }
        Ok(())
    }
}

/// Decomposed quote adjoints returned by [`LangnauCalibrationResult::pullback_lambda_adjoints`].
#[derive(Clone, Debug, PartialEq)]
pub struct LscQuotePullback {
    /// Adjoints w.r.t. the index surface quote vector.
    pub index_quote_adjoints: Vec<f64>,
    /// Per-constituent adjoints w.r.t. each constituent surface quote vector.
    pub constituent_quote_adjoints: Vec<Vec<f64>>,
    /// Adjoints w.r.t. the lower-triangular entries `(i > j)` of base correlation $R^{(0)}$.
    pub base_corr_pair_adjoints: Vec<f64>,
}

/// Output of [`LangnauQuantileLcCalibrator::calibrate`].
#[derive(Clone, Debug, PartialEq)]
pub struct LangnauCalibrationResult<T: Real = f64> {
    /// Calibrated LSC model with populated `local_correlation` and optional `calibration_ift`.
    pub model: LscCalibratedModel<T>,
    /// Matched comonotonic Gaussian quantiles $z_K = \Phi^{-1}(p_K)$ per `(expiry_idx, strike_idx)`.
    pub comonotonic_quantiles_z: Vec<Vec<T>>,
    /// Matched constituent spots $S_i^*(p_K)$ per `(expiry_idx, strike_idx, asset_idx)`.
    pub matched_constituent_spots: Vec<Vec<Vec<T>>>,
    /// Unclamped Langnau mixing factors $\lambda^{\mathrm{raw}}(t_m, K_g)$.
    pub raw_unclamped_lambdas: Vec<Vec<T>>,
    /// Count of `(t_m, K_g)` nodes clamped to `0` or `lambda_max`.
    pub clamped_nodes: usize,
    /// Exact implicit-function calibration sensitivity linking $\lambda_{\mathrm{LC}}$ to market quotes.
    pub ift_sensitivity: Option<IftSystemSensitivity>,
    /// Quote index layout corresponding to `ift_sensitivity`.
    pub quote_layout: LscCalibrationQuoteLayout,
}

impl<T: Real> LangnauCalibrationResult<T> {
    /// Pulls downstream sensitivities $\partial V / \partial \lambda_{\mathrm{LC}}(t_m, K_g)$
    /// back to index surface quotes, constituent surface quotes, and base correlation entries
    /// via [`IftSystemSensitivity::vjp`].
    pub fn pullback_lambda_adjoints(
        &self,
        flat_lambda_adjoints: &[f64],
    ) -> Result<LscQuotePullback, LscExoticError> {
        let ift = self.ift_sensitivity.as_ref().ok_or_else(|| {
            LscExoticError::InvalidInput(
                "IFT sensitivity was not enabled in LangnauCalibrationConfig".into(),
            )
        })?;
        self.quote_layout.validate(&self.model, Some(ift))?;
        pullback_lambda(ift, &self.quote_layout, flat_lambda_adjoints)
    }
}

impl LscCalibrationQuoteLayout {
    pub(super) fn validate<T: Real>(
        &self,
        model: &LscCalibratedModel<T>,
        ift: Option<&IftSystemSensitivity>,
    ) -> Result<(), LscExoticError> {
        let market = &model.market;
        let d = market.num_assets();
        check_dim(
            d,
            self.constituent_quote_counts.len(),
            "IFT constituent count",
        )?;
        check_dim(d, market.constituent_surfaces.len(), "IFT smile count")?;
        check_dim(
            d * d.saturating_sub(1) / 2,
            self.base_corr_pair_count,
            "IFT correlation pairs",
        )?;
        for (s, &n) in market
            .constituent_surfaces
            .iter()
            .zip(&self.constituent_quote_counts)
        {
            check_dim(s.num_quotes(), n, "IFT constituent quotes")?;
        }
        let total = self
            .constituent_quote_counts
            .iter()
            .copied()
            .chain([self.base_corr_pair_count])
            .try_fold(self.index_quote_count, usize::checked_add);
        if self.index_quote_count == 0 || total != Some(self.total_quotes) {
            return Err(LscExoticError::InvalidInput(
                "invalid IFT quote layout".into(),
            ));
        }
        if let Some(ift) = ift {
            let n = model.local_correlation.total_nodes();
            if ift.j_theta.shape() != (n, n)
                || ift.j_q.shape() != (n, self.total_quotes)
                || ift.lu.lu_internal().shape() != (n, n)
                || ift.lu_t.lu_internal().shape() != (n, n)
            {
                return Err(LscExoticError::InvalidInput(
                    "inconsistent IFT dimensions".into(),
                ));
            }
        }
        Ok(())
    }
}

pub(super) fn pullback_lambda(
    ift: &IftSystemSensitivity,
    layout: &LscCalibrationQuoteLayout,
    adjoints: &[f64],
) -> Result<LscQuotePullback, LscExoticError> {
    check_dim(ift.j_theta.nrows(), adjoints.len(), "flat_lambda_adjoints")?;
    if adjoints.iter().any(|v| !v.is_finite()) {
        return Err(LscExoticError::InvalidInput(
            "non-finite lambda adjoints".into(),
        ));
    }
    if ift
        .j_theta
        .iter()
        .chain(ift.j_q.iter())
        .chain(ift.lu.lu_internal().iter())
        .chain(ift.lu_t.lu_internal().iter())
        .any(|x| !x.is_finite())
    {
        return Err(LscExoticError::Numerical("non-finite IFT system".into()));
    }
    let raw = ift.vjp(adjoints);
    if raw.iter().any(|v| !v.is_finite()) {
        return Err(LscExoticError::Numerical(
            "non-finite quote pullback".into(),
        ));
    }
    let mut off = 0;
    let index_quote_adjoints = raw[off..off + layout.index_quote_count].to_vec();
    off += layout.index_quote_count;
    let mut constituent_quote_adjoints = Vec::with_capacity(layout.constituent_quote_counts.len());
    for &cnt in &layout.constituent_quote_counts {
        constituent_quote_adjoints.push(raw[off..off + cnt].to_vec());
        off += cnt;
    }
    let base_corr_pair_adjoints = raw[off..off + layout.base_corr_pair_count].to_vec();
    Ok(LscQuotePullback {
        index_quote_adjoints,
        constituent_quote_adjoints,
        base_corr_pair_adjoints,
    })
}

/// Deterministic comonotonic marginal-CDF quantile local-correlation calibrator (Langnau 2010;
/// Reghai 2010), fully generic over `<T: Real>` with exact 1D IFT root lifting and
/// [`IftSystemSensitivity`] market-quote pullbacks.
pub struct LangnauQuantileLcCalibrator;

impl LangnauQuantileLcCalibrator {
    /// Calibrates $\lambda_{\mathrm{LC}}(t_m, K_g) \in [0, \lambda_{\max}]$ on the requested
    /// `(expiries, strike_grid)` surface.
    pub fn calibrate<T: Real>(
        market: &LscMarketSpec<T>,
        index_surface: &LscSmileSurface<T>,
        config: &LangnauCalibrationConfig,
    ) -> Result<LangnauCalibrationResult<T>, LscExoticError> {
        TapeScope::rollback_on_err(|| {
            TapeScope::probe(|| market.validate().map(drop))?;
            index_surface.validate()?;
            config.validate()?;

            let quote_layout = build_quote_layout(market, index_surface);
            if config.compute_ift_sensitivity {
                // Both public result fields own J_theta, two LU factors and J_q.
                let n: usize = config.strike_grid.iter().map(Vec::len).sum();
                let bytes = (3 * n + quote_layout.total_quotes)
                    .checked_mul(n)
                    .and_then(|v| v.checked_mul(2 * size_of::<f64>()));
                if bytes.is_none_or(|b| b > MAX_LSC_IFT_BYTES) {
                    return Err(LscExoticError::WorkLimitExceeded(format!(
                        "Langnau dense IFT matrices exceed {MAX_LSC_IFT_BYTES} bytes"
                    )));
                }
            }

            let d = market.num_assets();
            let m_len = config.expiries.len();
            let m_f64 = market.to_f64();
            let mut z_grid = Vec::with_capacity(m_len);
            let mut spot_grid = Vec::with_capacity(m_len);
            let mut raw_lambda_grid = Vec::with_capacity(m_len);
            let mut lambda_grid = Vec::with_capacity(m_len);
            let mut clamped_nodes = 0usize;

            for m in 0..m_len {
                let t = config.expiries[m];
                let ks = &config.strike_grid[m];
                let fwds: Vec<T> = (0..d).map(|i| market.constituent_forward(i, t)).collect();
                let fwd_i = market.index_forward(t);

                let mut z_row = Vec::with_capacity(ks.len());
                let mut spot_row = Vec::with_capacity(ks.len());
                let mut raw_row = Vec::with_capacity(ks.len());
                let mut lam_row = Vec::with_capacity(ks.len());

                for &k_val in ks {
                    let (z_k, s_star) = solve_comonotonic_quantile(
                        market,
                        &m_f64,
                        &fwds,
                        t,
                        k_val,
                        config.root_tol,
                        config.max_iter,
                    )?;
                    let (a_star, delta_star, target_var) = eval_langnau_variance_components(
                        market,
                        index_surface,
                        &fwds,
                        fwd_i,
                        t,
                        k_val,
                        &s_star,
                    )?;
                    if !delta_star.all_lanes_finite() || delta_star.val() <= 0. {
                        return Err(LscExoticError::CalibrationFailed(format!(
                            "degenerate correlation spread B* - A* = {} at t={t}, K={k_val}",
                            delta_star.val()
                        )));
                    }
                    let raw_lam = (target_var - a_star) / delta_star;
                    if !raw_lam.all_lanes_finite() {
                        return Err(LscExoticError::Numerical(
                            "non-finite calibrated Langnau lambda".into(),
                        ));
                    }
                    let lam = if raw_lam.val() <= 0.0 {
                        clamped_nodes += 1;
                        T::zero()
                    } else if raw_lam.val() >= market.lambda_max {
                        clamped_nodes += 1;
                        T::from_f64(market.lambda_max)
                    } else {
                        raw_lam
                    };
                    z_row.push(z_k);
                    spot_row.push(s_star);
                    raw_row.push(raw_lam);
                    lam_row.push(lam);
                }
                z_grid.push(z_row);
                spot_grid.push(spot_row);
                raw_lambda_grid.push(raw_row);
                lambda_grid.push(lam_row);
            }

            let ift_sensitivity = if config.compute_ift_sensitivity {
                let idx_f64 = index_surface.to_f64();
                let lam_f64: Vec<Vec<f64>> = lambda_grid
                    .iter()
                    .map(|r| r.iter().map(|v| v.val()).collect())
                    .collect();
                let raw_f64: Vec<Vec<f64>> = raw_lambda_grid
                    .iter()
                    .map(|r| r.iter().map(|v| v.val()).collect())
                    .collect();
                Some(assemble_langnau_ift_system(
                    &m_f64,
                    &idx_f64,
                    config,
                    &lam_f64,
                    &raw_f64,
                    &quote_layout,
                )?)
            } else {
                None
            };

            let local_correlation = LscLocalCorrelationGrid::try_new(
                config.expiries.clone(),
                config.strike_grid.clone(),
                lambda_grid,
                market.lambda_max,
            )?;
            let model = LscCalibratedModel {
                market: market.clone(),
                local_correlation,
                calibration_ift: ift_sensitivity.clone(),
                quote_layout: Some(quote_layout.clone()),
            };

            Ok(LangnauCalibrationResult {
                model,
                comonotonic_quantiles_z: z_grid,
                matched_constituent_spots: spot_grid,
                raw_unclamped_lambdas: raw_lambda_grid,
                clamped_nodes,
                ift_sensitivity,
                quote_layout,
            })
        })
    }
}

fn build_quote_layout<T: Real>(
    market: &LscMarketSpec<T>,
    index_surface: &LscSmileSurface<T>,
) -> LscCalibrationQuoteLayout {
    let d = market.num_assets();
    let index_quote_count = index_surface.num_quotes();
    let constituent_quote_counts: Vec<usize> = market
        .constituent_surfaces
        .iter()
        .map(LscSmileSurface::num_quotes)
        .collect();
    let base_corr_pair_count = d * (d - 1) / 2;
    let total_quotes =
        index_quote_count + constituent_quote_counts.iter().sum::<usize>() + base_corr_pair_count;
    LscCalibrationQuoteLayout {
        index_quote_count,
        constituent_quote_counts,
        base_corr_pair_count,
        total_quotes,
    }
}

/// Evaluates constituent marginal quantile $S_i^*(z)$ solving $F_{S_i(t)}(S_i^*) = \Phi(z)$
/// and returns `(S_i^*, dS_i^*/dz, d2S_i^*/dz2)` with full AD lift via [`try_ift_lift_1d`].
fn constituent_quantile_spot_and_derivs<T: Real>(
    (surf, surf_f64): (&LscSmileSurface<T>, &LscSmileSurface<f64>),
    fwd: T,
    t: f64,
    z: T,
    tol: f64,
    max_iter: usize,
    need_derivs: bool,
) -> Result<(T, T, f64), LscExoticError> {
    match surf {
        LscSmileSurface::Flat(v) => {
            let st = *v * t.sqrt();
            let y = st * z - (*v * *v) * (0.5 * t);
            let s = fwd * y.exp();
            if !need_derivs {
                return Ok((s, T::zero(), 0.0));
            }
            let ds_dz = s * st;
            let d2s_dz2 = (ds_dz * st).val();
            Ok((s, ds_dz, d2s_dz2))
        }
        LscSmileSurface::ParametricSmile { .. } | LscSmileSurface::QuotedGrid { .. } => {
            let zv = z.val();
            let sig_atm = surf_f64.implied_vol_at_log_moneyness(t, 0.0)?;
            let st_atm = sig_atm * t.sqrt();
            let y_guess = -0.5 * sig_atm * sig_atm * t + st_atm * zv;

            // For |z| <= QUANTILE_Z_ABS_MAX solve exact Breeden-Litzenberger CDF F(y) = Phi(z).
            // Beyond that extreme tail, solve asymptotic probit -d2(y) = z to avoid Phi underflow.
            let use_exact_cdf = zv.abs() <= QUANTILE_Z_ABS_MAX;
            let primal_res = |y: f64| -> f64 {
                if use_exact_cdf {
                    let (cdf, _) = surf_f64
                        .marginal_cdf_and_density_y(t, y)
                        .unwrap_or((f64::NAN, f64::NAN));
                    cdf - zv.norm_cdf()
                } else {
                    let (w, _, _, _) =
                        surf_f64
                            .total_variance_jet(t, y)
                            .unwrap_or((f64::NAN, 0.0, 0.0, 0.0));
                    let sw = w.sqrt();
                    (y / sw + 0.5 * sw) - zv
                }
            };

            let mut lo = y_guess - 2.0 * st_atm.max(0.05);
            let mut hi = y_guess + 2.0 * st_atm.max(0.05);
            let mut f_lo = primal_res(lo);
            let mut f_hi = primal_res(hi);
            for _ in 0..32 {
                if f_lo.is_finite() && f_hi.is_finite() && f_lo <= 0.0 && f_hi >= 0.0 {
                    break;
                }
                if !f_lo.is_finite() || f_lo > 0.0 {
                    lo -= 2.0 * st_atm.max(0.1);
                    f_lo = primal_res(lo);
                }
                if !f_hi.is_finite() || f_hi < 0.0 {
                    hi += 2.0 * st_atm.max(0.1);
                    f_hi = primal_res(hi);
                }
            }
            if !f_lo.is_finite() || !f_hi.is_finite() || f_lo > 0.0 || f_hi < 0.0 {
                return Err(LscExoticError::CalibrationFailed(format!(
                    "failed to bracket constituent quantile at z={zv}, t={t}"
                )));
            }
            let mut y_star = brent_solve(primal_res, lo, hi, tol, max_iter).map_err(|_| {
                LscExoticError::CalibrationFailed(format!(
                    "Brent quantile inversion failed at z={zv}, t={t}"
                ))
            })?;

            // 3 Newton polish steps for machine accuracy.
            for _ in 0..3 {
                if use_exact_cdf {
                    let (cdf, fy) = surf_f64.marginal_cdf_and_density_y(t, y_star)?;
                    if fy <= 1e-24 {
                        break;
                    }
                    let step = (cdf - zv.norm_cdf()) / fy;
                    y_star -= step;
                    if step.abs() <= tol * (1.0 + y_star.abs()) {
                        break;
                    }
                } else {
                    let h = 1e-6;
                    let f0 = primal_res(y_star);
                    let df = (primal_res(y_star + h) - primal_res(y_star - h)) / (2.0 * h);
                    if df.abs() <= 1e-24 {
                        break;
                    }
                    let step = f0 / df;
                    y_star -= step;
                    if step.abs() <= tol * (1.0 + y_star.abs()) {
                        break;
                    }
                }
            }

            // Lift y_star into <T: Real> using try_ift_lift_1d (propagates BOTH surface quotes AND z).
            // Keep fy_t / d_probit_dy at detached primal y_star for the inner IFT lift, then
            // re-evaluate at y_t when forming dy_dz so d/dq(ds/dz) includes f_YY(y*) * dy*/dq.
            let (y_lifted, dy_dz, d2y_dz2) = if use_exact_cdf {
                let (cdf, fy_t) = surf.marginal_cdf_and_density_y(t, T::from_f64(y_star))?;
                let h = 1e-5;
                let (_, fy_p) = surf_f64.marginal_cdf_and_density_y(t, y_star + h)?;
                let (_, fy_m) = surf_f64.marginal_cdf_and_density_y(t, y_star - h)?;
                let fyy = (fy_p - fy_m) / (2.0 * h);
                let y_t =
                    try_ift_lift_1d(y_star, |_| cdf - z.norm_cdf(), fy_t, fyy).map_err(|e| {
                        LscExoticError::CalibrationFailed(format!(
                            "constituent quantile IFT lift: {e}"
                        ))
                    })?;
                if !need_derivs {
                    (y_t, T::zero(), 0.0)
                } else {
                    let (_, fy_lifted) = surf.marginal_cdf_and_density_y(t, y_t)?;
                    let phi_z = z.norm_pdf();
                    let dy_dz = phi_z / fy_lifted;
                    // d^2 y / dz^2 = (d/dz)(phi(z)/f_Y(y)) = (-z*phi(z) - f_YY*(dy/dz)^2)/f_Y
                    let dy0 = dy_dz.val();
                    let d2y = (-zv * phi_z.val() - fyy * dy0 * dy0) / fy_lifted.val();
                    (y_t, dy_dz, d2y)
                }
            } else {
                let (w_t, _, wy_t, _) = surf.total_variance_jet(t, T::from_f64(y_star))?;
                let sw = w_t.sqrt();
                let d_probit_dy =
                    (T::one() - (T::from_f64(y_star) * wy_t) / (w_t * 2.0) + wy_t * 0.25) / sw;
                let h = 1e-5;
                let dp = (primal_res(y_star + h) - 2.0 * primal_res(y_star)
                    + primal_res(y_star - h))
                    / (h * h);
                let y_t = try_ift_lift_1d(y_star, |y| (y / sw + sw * 0.5) - z, d_probit_dy, dp)
                    .map_err(|e| {
                        LscExoticError::CalibrationFailed(format!("tail quantile IFT lift: {e}"))
                    })?;
                if !need_derivs {
                    (y_t, T::zero(), 0.0)
                } else {
                    let (w_lifted, _, wy_lifted, _) = surf.total_variance_jet(t, y_t)?;
                    let sw_lifted = w_lifted.sqrt();
                    let d_probit_dy_lifted = (T::one() - (y_t * wy_lifted) / (w_lifted * 2.0)
                        + wy_lifted * 0.25)
                        / sw_lifted;
                    let dy_dz = T::one() / d_probit_dy_lifted;
                    let dy0 = dy_dz.val();
                    let d2y = -dp * dy0 * dy0 * dy0;
                    (y_t, dy_dz, d2y)
                }
            };

            let s = fwd * y_lifted.exp();
            if !need_derivs {
                return Ok((s, T::zero(), 0.0));
            }
            let ds_dz = s * dy_dz;
            let d2s_dz2 = s.val() * (d2y_dz2 + dy_dz.val() * dy_dz.val());
            Ok((s, ds_dz, d2s_dz2))
        }
    }
}

/// Solves $\sum_{i=1}^d \omega_i S_i^*(z_K) = K$ for the comonotonic Gaussian quantile $z_K$
/// via safeguarded Brent + Newton and lifts $z_K$ into `<T: Real>` via [`try_ift_lift_1d`].
fn solve_comonotonic_quantile<T: Real>(
    market: &LscMarketSpec<T>,
    market_f64: &LscMarketSpec<f64>,
    fwds: &[T],
    t: f64,
    strike_k: f64,
    tol: f64,
    max_iter: usize,
) -> Result<(T, Vec<T>), LscExoticError> {
    let d = market.num_assets();
    let eval_sum_f64 = |z: f64| -> Result<(f64, f64, f64), LscExoticError> {
        let (mut sum, mut d1, mut d2) = (0.0, 0.0, 0.0);
        for i in 0..d {
            let (s, ds, d2s) = constituent_quantile_spot_and_derivs(
                (
                    &market_f64.constituent_surfaces[i],
                    &market_f64.constituent_surfaces[i],
                ),
                fwds[i].val(),
                t,
                z,
                tol,
                max_iter,
                true,
            )?;
            let w = market_f64.index_weights[i];
            sum += w * s;
            d1 += w * ds;
            d2 += w * d2s;
        }
        Ok(((sum - strike_k) / strike_k, d1 / strike_k, d2 / strike_k))
    };

    let fwd_i = market_f64.index_forward(t);
    if !fwd_i.is_finite() || fwd_i <= 0. {
        return Err(LscExoticError::Numerical(
            "invalid Langnau index forward".into(),
        ));
    }
    let atm_avg_vol = market_f64
        .constituent_surfaces
        .iter()
        .map(|surf| surf.implied_vol_at_log_moneyness(t, 0.))
        .sum::<Result<f64, _>>()?
        / d as f64;
    let z0 = (log_ratio(strike_k, fwd_i) / (atm_avg_vol * t.sqrt()).max(1e-4)).clamp(-5.0, 5.0);

    let mut lo = z0 - 1.5;
    let mut hi = z0 + 1.5;
    let mut f_lo = eval_sum_f64(lo)?.0;
    let mut f_hi = eval_sum_f64(hi)?.0;
    for _ in 0..24 {
        if f_lo <= 0.0 && f_hi >= 0.0 {
            break;
        }
        if f_lo > 0.0 {
            lo -= 1.5;
            f_lo = eval_sum_f64(lo)?.0;
        }
        if f_hi < 0.0 {
            hi += 1.5;
            f_hi = eval_sum_f64(hi)?.0;
        }
    }
    if f_lo > 0.0 || f_hi < 0.0 {
        return Err(LscExoticError::CalibrationFailed(format!(
            "failed to bracket Langnau comonotonic quantile for K={strike_k}, t={t}"
        )));
    }

    let mut z_star = brent_solve(
        |z| eval_sum_f64(z).map_or(f64::NAN, |(r, _, _)| r),
        lo,
        hi,
        tol,
        max_iter,
    )
    .map_err(|_| {
        LscExoticError::CalibrationFailed(format!(
            "Langnau Brent comonotonic solve failed at K={strike_k}, t={t}"
        ))
    })?;

    // Newton polish for exact < 1e-14 primal residual.
    for _ in 0..4 {
        let (res, d1, _) = eval_sum_f64(z_star)?;
        if d1 <= 1e-24 {
            break;
        }
        let step = res / d1;
        z_star -= step;
        if step.abs() <= tol * (1.0 + z_star.abs()) {
            break;
        }
    }

    // Lift z_star into <T: Real> via try_ift_lift_1d.
    let (mut sum_s, mut g_z, mut g_zz) = (T::zero(), T::zero(), 0.0);
    for i in 0..d {
        let (s, ds, d2s) = constituent_quantile_spot_and_derivs(
            (
                &market.constituent_surfaces[i],
                &market_f64.constituent_surfaces[i],
            ),
            fwds[i],
            t,
            T::from_f64(z_star),
            tol,
            max_iter,
            true,
        )?;
        sum_s += market.index_weights[i] * s;
        g_z += market.index_weights[i] * ds;
        g_zz += market.index_weights[i].val() * d2s;
    }

    let z_lifted = try_ift_lift_1d(
        z_star,
        |_| (sum_s - T::from_f64(strike_k)) / strike_k,
        g_z / strike_k,
        g_zz / strike_k,
    )
    .map_err(|e| LscExoticError::CalibrationFailed(format!("Langnau outer IFT lift: {e}")))?;

    // Re-evaluate matched spots S_i*(z_lifted) so every S_i* carries full joint AD sensitivities.
    let mut s_star = Vec::with_capacity(d);
    for i in 0..d {
        let (s, _, _) = constituent_quantile_spot_and_derivs(
            (
                &market.constituent_surfaces[i],
                &market_f64.constituent_surfaces[i],
            ),
            fwds[i],
            t,
            z_lifted,
            tol,
            max_iter,
            false,
        )?;
        s_star.push(s);
    }
    Ok((z_lifted, s_star))
}

/// Divide Langnau's variance equation by K² before forming any products.
/// The residual and its IFT derivatives are invariant to a change in cash units.
fn eval_langnau_variance_components<T: Real>(
    market: &LscMarketSpec<T>,
    index_surface: &LscSmileSurface<T>,
    fwds: &[T],
    fwd_i: T,
    t: f64,
    strike_k: f64,
    s_star: &[T],
) -> Result<(T, T, T), LscExoticError> {
    let d = market.num_assets();
    let mut v = Vec::with_capacity(d);
    let mut sum_v = T::zero();
    for i in 0..d {
        let lv_i = market.constituent_surfaces[i].dupire_local_vol(t, s_star[i], fwds[i])?;
        let vi = market.index_weights[i] * s_star[i] / strike_k * lv_i;
        sum_v += vi;
        v.push(vi);
    }
    let mut a_star = T::zero();
    for i in 0..d {
        a_star += v[i] * v[i];
        for j in 0..i {
            let rij = (market.base_correlation[i][j] + market.base_correlation[j][i]) * 0.5;
            a_star += v[i] * v[j] * rij * 2.0;
        }
    }
    let b_star = sum_v * sum_v;
    let delta_star = b_star - a_star;
    let lv_idx = index_surface.dupire_local_vol(t, T::from_f64(strike_k), fwd_i)?;
    let target_var = lv_idx * lv_idx;
    Ok((a_star, delta_star, target_var))
}

/// Assembles the exact [`IftSystemSensitivity`] Jacobian `(J_theta, J_q)` for the Langnau
/// calibration system $F_a(\theta_a; q) = A_a^*(q) + \theta_a \Delta_a^*(q) - K_g^2 \sigma_{\mathrm{LV}, I}^2(t_m, K_g; q) = 0$
/// using an isolated [`TapeScope::guard`] with constant prefix checkpointing.
fn assemble_langnau_ift_system(
    market: &LscMarketSpec<f64>,
    index_surface: &LscSmileSurface<f64>,
    config: &LangnauCalibrationConfig,
    lambdas: &[Vec<f64>],
    raw_lambdas: &[Vec<f64>],
    layout: &LscCalibrationQuoteLayout,
) -> Result<IftSystemSensitivity, LscExoticError> {
    TapeScope::rollback_on_err(|| {
        let _guard = TapeScope::guard();
        let d = market.num_assets();
        let n_theta: usize = config.strike_grid.iter().map(Vec::len).sum();
        let n_q = layout.total_quotes;

        // Register all market quotes q as TapeVar inputs in the shared prefix.
        let mut q_vars: Vec<TapeVar<f64>> = Vec::with_capacity(n_q);
        let idx_q_raw = index_surface.quote_values();
        let idx_q_vars: Vec<TapeVar<f64>> = idx_q_raw
            .iter()
            .map(|&v| {
                let tv = TapeScope::with_active(|t| t.input(v));
                q_vars.push(tv);
                tv
            })
            .collect();
        let index_surface_tv = index_surface.with_updated_quotes(&idx_q_vars)?;

        let mut const_surfaces_tv = Vec::with_capacity(d);
        for surf in &market.constituent_surfaces {
            let cq: Vec<TapeVar<f64>> = surf
                .quote_values()
                .iter()
                .map(|&v| {
                    let tv = TapeScope::with_active(|t| t.input(v));
                    q_vars.push(tv);
                    tv
                })
                .collect();
            const_surfaces_tv.push(surf.with_updated_quotes(&cq)?);
        }

        let mut corr_tv = vec![vec![TapeVar::from_f64(0.0); d]; d];
        for i in 0..d {
            corr_tv[i][i] = TapeVar::from_f64(1.0);
            for j in 0..i {
                let tv = TapeScope::with_active(|t| {
                    t.input((market.base_correlation[i][j] + market.base_correlation[j][i]) * 0.5)
                });
                q_vars.push(tv);
                corr_tv[i][j] = tv;
                corr_tv[j][i] = tv;
            }
        }
        debug_assert_eq!(q_vars.len(), n_q);

        let rate_tv = match &market.rate {
            super::LscRateSchedule::Flat(r) => super::LscRateSchedule::Flat(TapeVar::from_f64(*r)),
            super::LscRateSchedule::PiecewiseConstant { times, rates } => {
                super::LscRateSchedule::PiecewiseConstant {
                    times: times.clone(),
                    rates: rates.iter().map(|&r| TapeVar::from_f64(r)).collect(),
                }
            }
        };
        let market_tv = LscMarketSpec {
            spots: market.spots.iter().map(|&v| TapeVar::from_f64(v)).collect(),
            index_weights: market
                .index_weights
                .iter()
                .map(|&v| TapeVar::from_f64(v))
                .collect(),
            rate: rate_tv,
            div_yields: market
                .div_yields
                .iter()
                .map(|&v| TapeVar::from_f64(v))
                .collect(),
            constituent_surfaces: const_surfaces_tv,
            base_correlation: corr_tv,
            lambda_max: market.lambda_max,
            jacobi: super::LscJacobiParams {
                alpha_0: TapeVar::from_f64(market.jacobi.alpha_0),
                kappa_rho: TapeVar::from_f64(market.jacobi.kappa_rho),
                alpha_bar: TapeVar::from_f64(market.jacobi.alpha_bar),
                xi_rho: TapeVar::from_f64(market.jacobi.xi_rho),
                eta_rho_index: TapeVar::from_f64(market.jacobi.eta_rho_index),
                coupling_scale: TapeVar::from_f64(market.jacobi.coupling_scale),
            },
        };

        TapeScope::set_mark();

        let mut j_theta = DMatrix::<f64>::zeros(n_theta, n_theta);
        let mut j_q = DMatrix::<f64>::zeros(n_theta, n_q);
        let mut row_idx = 0usize;

        for (m, &t) in config.expiries.iter().enumerate() {
            let fwds_tv: Vec<TapeVar<f64>> = (0..d)
                .map(|i| market_tv.constituent_forward(i, t))
                .collect();
            let fwd_i_tv = market_tv.index_forward(t);
            for (g, &k_val) in config.strike_grid[m].iter().enumerate() {
                let raw_l = raw_lambdas[m][g];
                let clamped = raw_l <= 0.0 || raw_l >= market.lambda_max;
                if clamped {
                    j_theta[(row_idx, row_idx)] = 1.0;
                } else {
                    let (_, s_star) = solve_comonotonic_quantile(
                        &market_tv,
                        market,
                        &fwds_tv,
                        t,
                        k_val,
                        config.root_tol,
                        config.max_iter,
                    )?;
                    let (a_star, delta_star, target_var) = eval_langnau_variance_components(
                        &market_tv,
                        &index_surface_tv,
                        &fwds_tv,
                        fwd_i_tv,
                        t,
                        k_val,
                        &s_star,
                    )?;
                    let residual = a_star + delta_star * lambdas[m][g] - target_var;
                    j_theta[(row_idx, row_idx)] = delta_star.val();
                    let adj = TapeScope::gradient_from(residual);
                    for (c, &qv) in q_vars.iter().enumerate() {
                        let gq = adj.gradient(qv);
                        if !gq.is_finite() {
                            return Err(LscExoticError::Numerical(
                                "non-finite Langnau IFT quote Jacobian entry".into(),
                            ));
                        }
                        j_q[(row_idx, c)] = gq;
                    }
                    TapeScope::rewind_to_mark();
                }
                row_idx += 1;
            }
        }

        Ok(IftSystemSensitivity::new(j_theta, j_q))
    })
}

/// Configuration for [`GuyonParticleLscCalibrator`].
#[derive(Clone, Debug, PartialEq)]
pub struct GuyonParticleConfig {
    /// Final calibration maturity $T > 0$.
    pub maturity: f64,
    /// Number of uniform calibration steps on $[0, T]$ (default `48`).
    pub n_time_steps: usize,
    /// Number of McKean–Vlasov particles (default `16_384`).
    pub n_particles: usize,
    /// Number of adaptive strike grid nodes per time slice (default `25`).
    pub n_strikes: usize,
    /// Half-width of adaptive log-forward strike grid in ATM std devs $\bar\sigma_I\sqrt{t}$ (default `3.5`).
    pub strike_std_devs: f64,
    /// Quartic-biweight bandwidth multiplier $c_{\mathrm{bw}}$ in $h = c_{\mathrm{bw}}\hat\sigma_x P^{-1/5}$ (default `1.6`).
    pub bandwidth_multiplier: f64,
    /// Minimum particle count inside the local quartic kernel window (default `48`).
    pub min_kernel_neighbors: usize,
    /// Deterministic Philox RNG seed (default `42`).
    pub seed: u64,
    /// Optional mandatory interior dates in `(0, maturity)` included as exact time knots.
    pub mandatory_times: Vec<f64>,
}

impl Default for GuyonParticleConfig {
    fn default() -> Self {
        Self {
            maturity: 1.0,
            n_time_steps: 48,
            n_particles: 16_384,
            n_strikes: 25,
            strike_std_devs: 3.5,
            bandwidth_multiplier: 1.6,
            min_kernel_neighbors: 48,
            seed: 42,
            mandatory_times: Vec::new(),
        }
    }
}

impl GuyonParticleConfig {
    fn validate(&self) -> Result<(), LscExoticError> {
        if !self.maturity.is_finite() || self.maturity <= 0.0 {
            return Err(LscExoticError::InvalidInput(
                "Guyon maturity must be finite and > 0".into(),
            ));
        }
        if self.n_time_steps == 0 {
            return Err(LscExoticError::InvalidInput(
                "Guyon n_time_steps must be >= 1".into(),
            ));
        }
        if self.n_time_steps > MAX_LSC_STEPS {
            return Err(LscExoticError::WorkLimitExceeded(format!(
                "Guyon n_time_steps {} exceeds MAX_LSC_STEPS ({MAX_LSC_STEPS})",
                self.n_time_steps
            )));
        }
        if self.n_particles < 64 {
            return Err(LscExoticError::InvalidInput(
                "Guyon n_particles must be >= 64".into(),
            ));
        }
        if self.n_particles > MAX_LSC_PARTICLES {
            return Err(LscExoticError::WorkLimitExceeded(format!(
                "Guyon n_particles {} exceeds MAX_LSC_PARTICLES ({MAX_LSC_PARTICLES})",
                self.n_particles
            )));
        }
        if self.n_strikes < 3 {
            return Err(LscExoticError::InvalidInput(
                "Guyon n_strikes must be >= 3".into(),
            ));
        }
        if self.n_strikes > MAX_LSC_STRIKES {
            return Err(LscExoticError::WorkLimitExceeded(format!(
                "Guyon n_strikes {} exceeds MAX_LSC_STRIKES ({MAX_LSC_STRIKES})",
                self.n_strikes
            )));
        }
        if !self.strike_std_devs.is_finite() || self.strike_std_devs <= 0.5 {
            return Err(LscExoticError::InvalidInput(
                "Guyon strike_std_devs must be finite and > 0.5".into(),
            ));
        }
        if !self.bandwidth_multiplier.is_finite() || self.bandwidth_multiplier <= 0.0 {
            return Err(LscExoticError::InvalidInput(
                "Guyon bandwidth_multiplier must be finite and > 0".into(),
            ));
        }
        if self.min_kernel_neighbors < 4 {
            return Err(LscExoticError::InvalidInput(
                "Guyon min_kernel_neighbors must be >= 4".into(),
            ));
        }
        if self
            .mandatory_times
            .iter()
            .any(|&t| !t.is_finite() || t <= 0.0 || t >= self.maturity)
        {
            return Err(LscExoticError::InvalidInput(
                "Guyon mandatory_times must be finite and strictly inside (0, maturity)".into(),
            ));
        }
        Ok(())
    }
}

/// Output of [`GuyonParticleLscCalibrator::calibrate`].
#[derive(Clone, Debug, PartialEq)]
pub struct GuyonCalibrationResult {
    /// Calibrated LSC model with $C^2$-PCHIP-ready local correlation leverage grid.
    pub model: LscCalibratedModel<f64>,
    /// Full calibration time grid $0 = t_0 < t_1 < \dots < t_N = T$.
    pub time_grid: Vec<f64>,
    /// Maximum absolute index implied-volatility error (in basis points) across diagnostic strikes at maturity.
    pub max_index_vol_error_bps: f64,
    /// Diagnostic maturity strikes where in-sample smile accuracy was checked.
    pub diagnostic_strikes: Vec<f64>,
    /// Target market index implied volatilities at `diagnostic_strikes`.
    pub target_index_vols: Vec<f64>,
    /// Reconstructed LSC particle implied volatilities at `diagnostic_strikes`.
    /// An exactly zero sampled OTM premium is reported as zero volatility.
    /// Prices outside Black bounds and failed inversions return a typed error.
    pub calibrated_index_vols: Vec<f64>,
    /// Fraction of `(t_k, K_g)` calibration nodes that hit the `[0, lambda_max]` boundary.
    pub clamped_fraction: f64,
}

/// McKean–Vlasov particle calibrator for Local-Stochastic Correlation (`LSC`) models
/// (Guyon 2014–2017) using scale-free normalized Nadaraya–Watson quartic-biweight conditional
/// expectations on $I_t$ and $C^2$ PCHIP strike interpolation.
pub struct GuyonParticleLscCalibrator;

impl GuyonParticleLscCalibrator {
    /// Calibrates the local correlation leverage surface $\ell(t_k, K_g)$ for a general
    /// deterministic ($\xi_\rho = 0$) or stochastic Jacobi ($\xi_\rho > 0, \eta_{\rho I} \in (-1, 1)$)
    /// multi-asset LSC model.
    pub fn calibrate(
        market: &LscMarketSpec<f64>,
        index_surface: &LscSmileSurface<f64>,
        config: &GuyonParticleConfig,
    ) -> Result<GuyonCalibrationResult, LscExoticError> {
        let l0 = market.validate()?;
        index_surface.validate()?;
        config.validate()?;

        let d = market.num_assets();
        let time_grid = build_calibration_time_grid(config)?;
        let n_steps = time_grid.len() - 1;
        let p_count = config.n_particles;
        let g_count = config.n_strikes;
        let lambda_max = market.lambda_max;
        let jac = market.jacobi;
        let stoch_active = jac.is_stochastic_active();
        let eta = jac.eta_rho_index;
        let sqrt_1m_eta2 = (1.0 - eta * eta).sqrt();

        // Particle state arrays: spots[p * d + i], index[p], alpha[p].
        let mut spots = vec![0.0_f64; p_count * d];
        let i0 = market.initial_index();
        for p in 0..p_count {
            spots[p * d..(p + 1) * d].copy_from_slice(&market.spots);
        }
        let mut index_vals = vec![i0; p_count];
        let mut alphas = vec![jac.alpha_0; p_count];

        let mut cal_times = Vec::with_capacity(n_steps);
        let mut cal_strikes = Vec::with_capacity(n_steps);
        let mut cal_lambdas = Vec::with_capacity(n_steps);
        let mut total_nodes = 0usize;
        let mut clamped_nodes = 0usize;

        // Exact initial t = 0 leverage matching at I_0.
        let ell_0 = compute_t0_leverage(market, index_surface, &l0, i0)?;
        let init_strikes = vec![i0 * 0.8, i0, i0 * 1.2];
        let init_lambdas = vec![ell_0; 3];
        cal_times.push(0.0);
        cal_strikes.push(init_strikes.clone());
        cal_lambdas.push(init_lambdas.clone());
        let mut current_slice = C2PchipSlice::try_new(init_strikes, init_lambdas)?;

        let rng = PhiloxRng::new(config.seed);
        let n_factors = d + 2;
        let mut normals = vec![0.0_f64; n_factors];
        let mut y_corr = vec![0.0_f64; d];
        let mut v_tilde = vec![0.0_f64; d];

        // Reusable particle regression scratch buffers.
        let mut log_idx = vec![0.0_f64; p_count];
        let mut a_tilde = vec![0.0_f64; p_count];
        let mut delta_tilde = vec![0.0_f64; p_count];
        let mut order: Vec<usize> = (0..p_count).collect();
        let mut sorted_x = vec![0.0_f64; p_count];
        let mut sorted_a = vec![0.0_f64; p_count];
        let mut sorted_delta = vec![0.0_f64; p_count];
        let mut sorted_alpha = vec![0.0_f64; p_count];

        for step in 0..n_steps {
            let t0 = time_grid[step];
            let t1 = time_grid[step + 1];
            let dt = t1 - t0;
            let sqrt_dt = dt.sqrt();
            let r_step = market.rate.interval_rate(t0, t1);
            let fwds_t0: Vec<f64> = (0..d).map(|i| market.constituent_forward(i, t0)).collect();
            let exp_kappa = (-jac.kappa_rho * dt).exp();

            // Advance all P particles from t0 to t1 via O(d) FMA mixing + log-Euler + Milstein Jacobi.
            for p in 0..p_count {
                let s_slice = &mut spots[p * d..(p + 1) * d];
                let idx_p = index_vals[p];
                let alpha_p = alphas[p];
                let ell_p = current_slice.eval(idx_p);
                let lam_p = (ell_p + jac.coupling_scale * alpha_p).clamp(0.0, lambda_max);
                let sqrt_1m_lam = (1.0 - lam_p).sqrt();
                let sqrt_lam = lam_p.sqrt();

                fill_path_step_normals(&rng, true, p, step, n_factors, &mut normals);
                let eps = &normals[..d];
                let eps_sys = normals[d];
                let eps_perp = normals[d + 1];

                // y_corr = L_0 * eps (L_0 factored once at t = 0).
                for (i, yc) in y_corr.iter_mut().enumerate().take(d) {
                    let mut sum = 0.0;
                    let row_off = i * d;
                    for j in 0..=i {
                        sum += l0[row_off + j] * eps[j];
                    }
                    *yc = sum;
                }

                let mut next_idx = 0.0;
                for i in 0..d {
                    let si = s_slice[i];
                    let lv = market.constituent_surfaces[i].dupire_local_vol(t0, si, fwds_t0[i])?;
                    let dw_i = sqrt_1m_lam.mul_add(y_corr[i], sqrt_lam * eps_sys) * sqrt_dt;
                    let s_next = si
                        * ((r_step - market.div_yields[i] - 0.5 * lv * lv) * dt + lv * dw_i).exp();
                    s_slice[i] = s_next;
                    next_idx += market.index_weights[i] * s_next;
                }
                if !next_idx.is_finite() || next_idx <= 0. {
                    return Err(LscExoticError::Numerical("invalid particle index".into()));
                }
                index_vals[p] = next_idx;

                if stoch_active {
                    let db_rho = (eta * eps_sys + sqrt_1m_eta2 * eps_perp) * sqrt_dt;
                    let one_m_a2 = (1.0 - alpha_p * alpha_p).max(1e-12);
                    let raw_a = jac.alpha_bar
                        + (alpha_p - jac.alpha_bar) * exp_kappa
                        + jac.xi_rho * one_m_a2.sqrt() * db_rho
                        - 0.5 * jac.xi_rho * jac.xi_rho * alpha_p * (db_rho * db_rho - dt);
                    alphas[p] = smooth_jacobi_clamp(raw_a);
                }
            }

            // Calibrate slice t1 (used for step + 1 -> step + 2) for interior steps.
            if step + 1 < n_steps {
                let fwds_t1: Vec<f64> = (0..d).map(|i| market.constituent_forward(i, t1)).collect();
                let fwd_i_t1 = market.index_forward(t1);

                // Compute scale-free normalized variance ratios (A/I^2, (B-A)/I^2) per particle.
                let mut sum_x = 0.0;
                let mut sum_x2 = 0.0;
                for p in 0..p_count {
                    let s_slice = &spots[p * d..(p + 1) * d];
                    let inv_idx = 1.0 / index_vals[p];
                    let xp = log_ratio(index_vals[p], fwd_i_t1);
                    log_idx[p] = xp;
                    sum_x += xp;
                    sum_x2 += xp * xp;

                    let mut sum_vt = 0.0;
                    for i in 0..d {
                        let lv = market.constituent_surfaces[i]
                            .dupire_local_vol(t1, s_slice[i], fwds_t1[i])?;
                        let vt = market.index_weights[i] * s_slice[i] * inv_idx * lv;
                        v_tilde[i] = vt;
                        sum_vt += vt;
                    }
                    // ||L_0^T v_tilde||^2 = v_tilde^T R^{(0)} v_tilde.
                    let mut at = 0.0;
                    for j in 0..d {
                        let mut acc = 0.0;
                        for i in j..d {
                            acc += l0[i * d + j] * v_tilde[i];
                        }
                        at += acc * acc;
                    }
                    let bt = sum_vt * sum_vt;
                    a_tilde[p] = at;
                    delta_tilde[p] = (bt - at).max(0.);
                }

                // Sort particles by log-index for exact O(log P) compact-kernel windowing.
                order.sort_unstable_by(|&a, &b| log_idx[a].total_cmp(&log_idx[b]));
                for (pos, &p) in order.iter().enumerate() {
                    sorted_x[pos] = log_idx[p];
                    sorted_a[pos] = a_tilde[p];
                    sorted_delta[pos] = delta_tilde[p];
                    sorted_alpha[pos] = alphas[p];
                }

                let mean_x = sum_x / p_count as f64;
                let std_x = ((sum_x2 / p_count as f64 - mean_x * mean_x).max(1e-10)).sqrt();
                let h_base =
                    (config.bandwidth_multiplier * std_x * (p_count as f64).powf(-0.2)).max(1e-4);
                let min_nb = config.min_kernel_neighbors.min(p_count / 2).max(4);

                let atm_iv = index_surface.implied_vol_at_log_moneyness(t1, 0.0)?;
                let half_span = config.strike_std_devs * atm_iv * t1.sqrt();
                let mut slice_strikes = Vec::with_capacity(g_count);
                let mut slice_lambdas = Vec::with_capacity(g_count);
                for g in 0..g_count {
                    let frac = -1.0 + 2.0 * (g as f64) / (g_count - 1) as f64;
                    let y_g = frac * half_span;
                    let k_g = fwd_i_t1 * y_g.exp();
                    let lv_idx = index_surface.dupire_local_vol_at_log_moneyness(t1, y_g)?;
                    let target_v = lv_idx * lv_idx;
                    if !k_g.is_finite() || k_g <= 0. {
                        return Err(LscExoticError::Numerical("invalid Guyon strike".into()));
                    }

                    let (ell_g, hit_clamp) = nadaraya_watson_biweight_leverage(
                        y_g,
                        target_v,
                        h_base,
                        min_nb,
                        &sorted_x,
                        &sorted_a,
                        &sorted_delta,
                        &sorted_alpha,
                        jac.coupling_scale,
                        stoch_active,
                        lambda_max,
                        market,
                        index_surface,
                        &fwds_t1,
                        fwd_i_t1,
                        t1,
                        k_g,
                    )?;
                    total_nodes += 1;
                    if hit_clamp {
                        clamped_nodes += 1;
                    }
                    slice_strikes.push(k_g);
                    slice_lambdas.push(ell_g);
                }
                current_slice =
                    C2PchipSlice::try_new(slice_strikes.clone(), slice_lambdas.clone())?;
                cal_times.push(t1);
                cal_strikes.push(slice_strikes);
                cal_lambdas.push(slice_lambdas);
            }
        }

        // In-sample maturity smile diagnostic using calibrated particle cloud at T
        // with exact zero-mean forward control variate (E[I_T] == F_I(T)).
        let maturity = config.maturity;
        let fwd_t = market.index_forward(maturity);
        if !fwd_t.is_finite() || fwd_t <= 0. {
            return Err(LscExoticError::Numerical(
                "invalid diagnostic forward".into(),
            ));
        }
        // Keep the control variate and Black inversion in forward units.
        for value in &mut index_vals {
            *value /= fwd_t;
        }
        let fwd_err = index_vals.iter().sum::<f64>() / p_count as f64 - 1.;
        let moneyness = [0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15];
        let mut diagnostic_strikes = Vec::with_capacity(moneyness.len());
        let mut target_index_vols = Vec::with_capacity(moneyness.len());
        let mut calibrated_index_vols = Vec::with_capacity(moneyness.len());
        let mut max_err_bps = 0.0_f64;

        for &m_ratio in &moneyness {
            let k = fwd_t * m_ratio;
            let is_call = m_ratio >= 1.;
            let sum_payoff: f64 = index_vals
                .iter()
                .map(|&idx| {
                    if is_call {
                        (idx - m_ratio).max(0.0)
                    } else {
                        (m_ratio - idx).max(0.0)
                    }
                })
                .sum();
            let raw_undisc = sum_payoff / p_count as f64;
            let target_iv = index_surface.implied_vol(maturity, k, fwd_t)?;
            let st = target_iv * maturity.sqrt();
            let d1 = (-m_ratio.ln() + 0.5 * st * st) / st;
            let bs_delta = if is_call {
                d1.norm_cdf()
            } else {
                d1.norm_cdf() - 1.0
            };
            let undiscounted = raw_undisc - bs_delta * fwd_err;
            let cal_iv = if undiscounted == 0. {
                0.
            } else {
                implied_black_vol(1., m_ratio, maturity, undiscounted, is_call).map_err(|e| {
                    LscExoticError::CalibrationFailed(format!("Guyon smile diagnostic K={k}: {e}"))
                })?
            };
            let err_bps = (cal_iv - target_iv).abs() * 10_000.0;
            if !err_bps.is_finite() {
                return Err(LscExoticError::Numerical(
                    "invalid Guyon smile error".into(),
                ));
            }
            max_err_bps = max_err_bps.max(err_bps);
            diagnostic_strikes.push(k);
            target_index_vols.push(target_iv);
            calibrated_index_vols.push(cal_iv);
        }

        let local_correlation =
            LscLocalCorrelationGrid::try_new(cal_times, cal_strikes, cal_lambdas, lambda_max)?;
        let model = LscCalibratedModel::try_new(market.clone(), local_correlation)?;
        let clamped_fraction = if total_nodes > 0 {
            clamped_nodes as f64 / total_nodes as f64
        } else {
            0.0
        };

        Ok(GuyonCalibrationResult {
            model,
            time_grid,
            max_index_vol_error_bps: max_err_bps,
            diagnostic_strikes,
            target_index_vols,
            calibrated_index_vols,
            clamped_fraction,
        })
    }
}

fn build_calibration_time_grid(config: &GuyonParticleConfig) -> Result<Vec<f64>, LscExoticError> {
    let mut times = Vec::with_capacity(config.n_time_steps + config.mandatory_times.len() + 1);
    times.push(0.);
    for k in 1..config.n_time_steps {
        let t = config.maturity * (k as f64 / config.n_time_steps as f64);
        if t <= times[k - 1] || t >= config.maturity {
            return Err(LscExoticError::Numerical(
                "unrepresentable Guyon time step".into(),
            ));
        }
        times.push(t);
    }
    times.push(config.maturity);
    times.extend_from_slice(&config.mandatory_times);
    times.sort_by(f64::total_cmp);
    times.dedup();
    if times.len() - 1 > MAX_LSC_STEPS {
        return Err(LscExoticError::WorkLimitExceeded(
            "merged Guyon time grid exceeds MAX_LSC_STEPS".into(),
        ));
    }
    Ok(times)
}

fn compute_t0_leverage(
    market: &LscMarketSpec<f64>,
    index_surface: &LscSmileSurface<f64>,
    l0: &[f64],
    i0: f64,
) -> Result<f64, LscExoticError> {
    let d = market.num_assets();
    let mut vt = Vec::with_capacity(d);
    let mut sum_vt = 0.0;
    for i in 0..d {
        let lv = market.constituent_surfaces[i].dupire_local_vol_at_log_moneyness(0.0, 0.0)?;
        let v = market.index_weights[i] * market.spots[i] / i0 * lv;
        sum_vt += v;
        vt.push(v);
    }
    let mut a0 = 0.0;
    for j in 0..d {
        let mut acc = 0.0;
        for i in j..d {
            acc += l0[i * d + j] * vt[i];
        }
        a0 += acc * acc;
    }
    let b0 = sum_vt * sum_vt;
    let delta0 = b0 - a0;
    if !delta0.is_finite() || delta0 <= 0. {
        return Err(LscExoticError::CalibrationFailed(
            "degenerate initial variance spread".into(),
        ));
    }
    let lv_idx0 = index_surface.dupire_local_vol_at_log_moneyness(0.0, 0.0)?;
    let target_lam = ((lv_idx0 * lv_idx0 - a0) / delta0).clamp(0.0, market.lambda_max);
    Ok(target_lam - market.jacobi.coupling_scale * market.jacobi.alpha_0)
}

/// Evaluates Nadaraya–Watson quartic-biweight conditional expectation on sorted log-index
/// particles, solving the exact 1D monotone clamp-aware Gyöngy equation when stochastic
/// correlation is active, with smooth Langnau tail blending beyond particle support.
#[allow(clippy::too_many_arguments)]
fn nadaraya_watson_biweight_leverage(
    x_q: f64,
    target_v: f64,
    h_base: f64,
    min_nb: usize,
    sorted_x: &[f64],
    sorted_a: &[f64],
    sorted_delta: &[f64],
    sorted_alpha: &[f64],
    coupling_scale: f64,
    stoch_active: bool,
    lambda_max: f64,
    market: &LscMarketSpec<f64>,
    index_surface: &LscSmileSurface<f64>,
    fwds_t: &[f64],
    fwd_i_t: f64,
    t: f64,
    k_g: f64,
) -> Result<(f64, bool), LscExoticError> {
    let n = sorted_x.len();
    let center = sorted_x.partition_point(|&x| x < x_q);

    // Find window [lo, hi) containing at least min_nb particles within bandwidth h_eff.
    let mut h_eff = h_base;
    let mut lo = sorted_x.partition_point(|&x| x < x_q - h_eff);
    let mut hi = sorted_x.partition_point(|&x| x <= x_q + h_eff);
    if hi - lo < min_nb {
        let half = min_nb / 2;
        lo = center.saturating_sub(half);
        hi = (lo + min_nb).min(n);
        if hi - lo < min_nb {
            lo = hi.saturating_sub(min_nb);
        }
        let max_dist = (x_q - sorted_x[lo])
            .abs()
            .max((sorted_x[hi - 1] - x_q).abs());
        h_eff = (max_dist * 1.15).max(h_base);
    }

    let inv_h = 1.0 / h_eff;
    let mut sum_w = 0.0;
    let mut sum_wa = 0.0;
    let mut sum_wdelta = 0.0;
    let mut sum_walpha_delta = 0.0;

    for i in lo..hi {
        let u = (sorted_x[i] - x_q) * inv_h;
        if u.abs() >= 1.0 {
            continue;
        }
        let one_m_u2 = 1.0 - u * u;
        let w = one_m_u2 * one_m_u2;
        sum_w += w;
        sum_wa += w * sorted_a[i];
        sum_wdelta += w * sorted_delta[i];
        sum_walpha_delta += w * sorted_alpha[i] * sorted_delta[i];
    }

    let (ell_particle, hit_clamp) = if sum_w <= 1e-30 || sum_wdelta <= 1e-30 {
        let langnau_lam = langnau_fallback_lambda(market, index_surface, fwds_t, fwd_i_t, t, k_g)?;
        let raw = langnau_lam - coupling_scale * market.jacobi.alpha_bar;
        (raw, raw <= 0.0 || raw >= lambda_max)
    } else if !stoch_active {
        let raw = (target_v * sum_w - sum_wa) / sum_wdelta;
        let clamped = raw.clamp(0.0, lambda_max);
        (clamped, raw <= 0.0 || raw >= lambda_max)
    } else {
        // Exact 1D monotone clamp-aware Gyöngy solve:
        // g(ell) = sum_i w_i * [A_i + clamp(ell + c_alpha * alpha_i, 0, lambda_max) * Delta_i] / sum_w = target_v.
        let eval_g = |ell: f64| -> f64 {
            let mut acc = 0.0;
            for i in lo..hi {
                let u = (sorted_x[i] - x_q) * inv_h;
                if u.abs() >= 1.0 {
                    continue;
                }
                let one_m_u2 = 1.0 - u * u;
                let w = one_m_u2 * one_m_u2;
                let lam = (ell + coupling_scale * sorted_alpha[i]).clamp(0.0, lambda_max);
                acc += w * (sorted_a[i] + lam * sorted_delta[i]);
            }
            acc / sum_w
        };

        let ell_lo = -coupling_scale;
        let ell_hi = lambda_max + coupling_scale;
        let ell_init = (target_v * sum_w - sum_wa - coupling_scale * sum_walpha_delta) / sum_wdelta;
        let g_lo = eval_g(ell_lo);
        let g_hi = eval_g(ell_hi);
        if target_v <= g_lo {
            (ell_lo, true)
        } else if target_v >= g_hi {
            (ell_hi, true)
        } else if (eval_g(ell_init) - target_v).abs() <= 1e-12 * target_v.max(1e-8) {
            (ell_init, false)
        } else {
            let solved = brent_solve(|e| eval_g(e) - target_v, ell_lo, ell_hi, 1e-11, 64)
                .unwrap_or_else(|_| ell_init.clamp(ell_lo, ell_hi));
            (solved, false)
        }
    };

    // Smooth far-tail blend toward Langnau analytic LC outside the [0.5%, 99.5%] particle cloud
    // to prevent tail extrapolation noise without affecting interior calibration accuracy.
    let q_lo = sorted_x[(n / 200).min(n - 1)];
    let q_hi = sorted_x[n - 1 - (n / 200).min(n - 1)];
    let dist_out = if x_q < q_lo {
        q_lo - x_q
    } else if x_q > q_hi {
        x_q - q_hi
    } else {
        0.0
    };
    if dist_out > 0.0 {
        let blend = (dist_out / (2.0 * h_base)).clamp(0.0, 1.0);
        let smooth_w = blend * blend * (3.0 - 2.0 * blend);
        let langnau_lam = langnau_fallback_lambda(market, index_surface, fwds_t, fwd_i_t, t, k_g)?;
        let langnau_ell = langnau_lam - coupling_scale * market.jacobi.alpha_bar;
        return Ok((
            (1.0 - smooth_w) * ell_particle + smooth_w * langnau_ell,
            hit_clamp,
        ));
    }

    Ok((ell_particle, hit_clamp))
}

#[allow(clippy::too_many_arguments)]
fn langnau_fallback_lambda(
    market: &LscMarketSpec<f64>,
    index_surface: &LscSmileSurface<f64>,
    fwds_t: &[f64],
    fwd_i_t: f64,
    t: f64,
    k_g: f64,
) -> Result<f64, LscExoticError> {
    let (_, s_star) = solve_comonotonic_quantile(market, market, fwds_t, t, k_g, 1e-10, 64)?;
    let (a_star, delta_star, target_var) =
        eval_langnau_variance_components(market, index_surface, fwds_t, fwd_i_t, t, k_g, &s_star)?;
    if delta_star <= 0. {
        return Ok(0.0);
    }
    Ok(((target_var - a_star) / delta_star).clamp(0.0, market.lambda_max))
}
