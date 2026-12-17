//! OREAnalytics-aligned Historical Scenario Generation (`historicalscenariogenerator.hpp`)
//! and Par-to-Zero Stress Scenario Conversion (`parstressscenarioconverter.hpp`).

use ql_ad::{Dual, Dual2, Real, TapeScope};
use ql_credit::SurvivalProbabilityCurve;
use ql_curves::{
    DiscountCurve, GlobalBootstrapOptions, MultiCurveHelper, MultiCurveJet2Evaluator,
    YieldTermStructure,
};
use ql_time::Date;
use std::collections::BTreeMap;
use std::sync::Arc;
use thiserror::Error;

use crate::{
    CreditZeroPillarKind, CustomMultiCurveHelperBuilder, MultiCurveGroupSpec, MultiCurveInstrument,
    MultiCurveMarketSnapshot, MultiCurvePortfolioDag, MultiCurvePortfolioError, MultiCurveTrade,
    ParCdsInstrument, ParCurveInstrument, ParJacobianRegularization, ParSensitivityError,
    PnlExplainEngine, PnlExplainError, RiskFactorLayout, ZeroToParConverter,
    apply_hazard_shifts_to_credit_curve, apply_zero_shifts_to_curves, canonical_f64_bits,
    empirical_expected_shortfall, empirical_var, snapshot_factor_vector,
};

/// Errors produced by [`HistoricalScenarioGenerator`] and [`ParStressScenarioConverter`].
#[derive(Debug, Clone, PartialEq, Error)]
pub enum ScenarioStressError {
    #[error("requires at least {0} dated snapshots, got {1}")]
    InsufficientHistory(usize, usize),
    #[error("dates must be strictly increasing at {0}: {1} >= {2}")]
    UnsortedDates(usize, Date, Date),
    #[error("positive value required for {0:?} in {1} (got {2})")]
    NonPositiveValue(ScenarioReturnKind, &'static str, f64),
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("exact re-bootstrap failed for {0}: {1} (residual={2:e})")]
    BootstrapFailed(String, String, f64),
    #[error(transparent)]
    ParSensitivity(#[from] ParSensitivityError),
    #[error(transparent)]
    Portfolio(#[from] MultiCurvePortfolioError),
    #[error(transparent)]
    PnlExplain(#[from] PnlExplainError),
    #[error("credit error: {0}")]
    Credit(String),
}

fn inv(msg: impl Into<String>) -> ScenarioStressError {
    ScenarioStressError::InvalidInput(msg.into())
}

fn req_pos(
    value: f64,
    kind: ScenarioReturnKind,
    ctx: &'static str,
) -> Result<(), ScenarioStressError> {
    (value > 0.0)
        .then_some(())
        .ok_or(ScenarioStressError::NonPositiveValue(kind, ctx, value))
}

// --- Part 1: HistoricalScenarioGenerator ---

/// Return transformation applied between historical observation dates and onto the base market.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScenarioReturnKind {
    Absolute,
    Relative,
    Log,
}

/// Holding-period window extraction mode over sorted historical dates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WindowOverlapMode {
    #[default]
    Overlapping,
    NonOverlapping,
}

/// Per-factor-class [`ScenarioReturnKind`] mapping matching [`RiskFactorLayout`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScenarioReturnConfig {
    pub ir_curves: ScenarioReturnKind,
    pub fx_spots: ScenarioReturnKind,
    pub eq_spots: ScenarioReturnKind,
    pub ir_lgm_alphas: ScenarioReturnKind,
    pub fx_vols: ScenarioReturnKind,
    pub eq_vols: ScenarioReturnKind,
    pub correlations: ScenarioReturnKind,
}

impl Default for ScenarioReturnConfig {
    fn default() -> Self {
        Self {
            ir_curves: ScenarioReturnKind::Absolute,
            correlations: ScenarioReturnKind::Absolute,
            ..Self::uniform(ScenarioReturnKind::Relative)
        }
    }
}

impl ScenarioReturnConfig {
    pub fn uniform(k: ScenarioReturnKind) -> Self {
        Self {
            ir_curves: k,
            fx_spots: k,
            eq_spots: k,
            ir_lgm_alphas: k,
            fx_vols: k,
            eq_vols: k,
            correlations: k,
        }
    }

    pub fn return_kind_for_factor(&self, l: &RiskFactorLayout, i: usize) -> ScenarioReturnKind {
        match i {
            x if x < l.total_curve_quotes => self.ir_curves,
            x if x < l.eq_spot_offset => self.fx_spots,
            x if x < l.ir_lgm_alpha_offset => self.eq_spots,
            x if x < l.fx_vol_offset => self.ir_lgm_alphas,
            x if x < l.eq_vol_offset => self.fx_vols,
            x if x < l.correlation_offset => self.eq_vols,
            _ => self.correlations,
        }
    }
}

/// Configuration for [`HistoricalScenarioGenerator`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HistoricalScenarioConfig {
    pub mpor_steps: usize,
    pub overlap_mode: WindowOverlapMode,
    pub return_config: ScenarioReturnConfig,
    /// Optional Hull–White EWMA decay $\lambda \in (0, 1)$ scaling shocks by $\hat{\sigma}_{\text{current}} / \hat{\sigma}_t$.
    pub ewma_lambda: Option<f64>,
    pub clamp_correlations: bool,
}

impl Default for HistoricalScenarioConfig {
    fn default() -> Self {
        Self {
            mpor_steps: 1,
            overlap_mode: WindowOverlapMode::Overlapping,
            return_config: ScenarioReturnConfig::default(),
            ewma_lambda: None,
            clamp_correlations: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct DatedMarketSnapshot {
    pub date: Date,
    pub snapshot: MultiCurveMarketSnapshot,
}

#[derive(Clone, Debug)]
pub struct GeneratedHistoricalScenario {
    pub scenario_index: usize,
    pub start_date: Date,
    pub end_date: Date,
    pub snapshot: MultiCurveMarketSnapshot,
    pub raw_returns: Vec<f64>,
    pub vol_scalings: Vec<f64>,
    pub factor_shifts: Vec<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HistoricalScenarioPnlRow {
    pub scenario_index: usize,
    pub start_date: Date,
    pub end_date: Date,
    pub scenario_npv: f64,
    pub full_reval_pnl: f64,
    pub first_order_delta_pnl: f64,
    pub second_order_gamma_pnl: f64,
    pub taylor_pnl: f64,
    pub approximation_error: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TaylorApproximationDiagnostics {
    pub max_abs_error: f64,
    pub mean_abs_error: f64,
    pub rmse: f64,
    pub relative_rmse: Option<f64>,
    pub correlation: Option<f64>,
    pub var_error: f64,
    pub es_error: f64,
    pub max_error_scenario_index: usize,
    pub max_abs_delta_only_error: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HistoricalSimulationReport {
    pub confidence: f64,
    pub base_npv: f64,
    pub hs_var: f64,
    pub hs_es: f64,
    pub taylor_var: f64,
    pub taylor_es: f64,
    pub scenarios: Vec<HistoricalScenarioPnlRow>,
    pub worst_scenarios: Vec<HistoricalScenarioPnlRow>,
    pub diagnostics: TaylorApproximationDiagnostics,
}

/// Generic `<T: Real>` historical return transform wrapped in [`TapeScope::rollback_on_err`].
pub fn try_historical_return<T: Real>(
    v_start: T,
    v_end: T,
    kind: ScenarioReturnKind,
) -> Result<T, ScenarioStressError> {
    TapeScope::rollback_on_err(|| {
        if !(v_start.all_lanes_finite() && v_end.all_lanes_finite()) {
            return Err(inv("non-finite historical values"));
        }
        if kind != ScenarioReturnKind::Absolute {
            req_pos(v_start.val(), kind, "historical start")?;
            req_pos(v_end.val(), kind, "historical end")?;
        }
        let r = match kind {
            ScenarioReturnKind::Absolute => v_end - v_start,
            ScenarioReturnKind::Relative => v_end / v_start - T::one(),
            ScenarioReturnKind::Log => (v_end / v_start).ln(),
        };
        r.all_lanes_finite()
            .then_some(r)
            .ok_or_else(|| inv("non-finite return"))
    })
}

/// Generic `<T: Real>` application of a volatility-scaled return onto `base`,
/// wrapped in [`TapeScope::rollback_on_err`].
pub fn try_apply_historical_return<T: Real>(
    base: T,
    raw_return: T,
    vol_scale: T,
    kind: ScenarioReturnKind,
) -> Result<T, ScenarioStressError> {
    TapeScope::rollback_on_err(|| {
        if !(base.all_lanes_finite()
            && raw_return.all_lanes_finite()
            && vol_scale.all_lanes_finite())
            || vol_scale.val() < 0.0
        {
            return Err(inv("invalid apply_historical_return inputs"));
        }
        if kind != ScenarioReturnKind::Absolute {
            req_pos(base.val(), kind, "base quote")?;
        }
        let s = raw_return * vol_scale;
        let out = match kind {
            ScenarioReturnKind::Absolute => base + s,
            ScenarioReturnKind::Relative => {
                let mult = T::one() + s;
                req_pos(mult.val(), kind, "scaled relative multiplier")?;
                base * mult
            }
            ScenarioReturnKind::Log => base * s.exp(),
        };
        if !out.all_lanes_finite() {
            return Err(inv("non-finite generated quote"));
        }
        if kind != ScenarioReturnKind::Absolute {
            req_pos(out.val(), kind, "generated quote")?;
        }
        Ok(out)
    })
}

fn ewma_variance_path<T: Real>(rets: &[T], lambda: f64) -> Vec<T> {
    let m = rets.len();
    if rets.iter().all(|r| r.val() == 0.0) {
        return vec![T::zero(); m + 1];
    }
    let init = if rets[..m.min(10)].iter().any(|r| r.val() != 0.0) {
        &rets[..m.min(10)]
    } else {
        rets
    };
    let var0 = init.iter().fold(T::zero(), |a, &r| a + r * r) / T::from_f64(init.len() as f64);
    let (lam, one_m) = (T::from_f64(lambda), T::from_f64(1.0 - lambda));
    let mut vars = Vec::with_capacity(m + 1);
    vars.push(var0);
    for (t, &r) in rets.iter().enumerate() {
        vars.push(lam * vars[t] + one_m * (r * r));
    }
    vars
}

/// Hull–White EWMA volatility-scaled 1-step returns $u_t(\hat{\sigma}_{\text{current}}/\hat{\sigma}_t)$
/// and $\hat{\sigma}_{\text{current}}$ over `<T: Real>`, wrapped in [`TapeScope::rollback_on_err`].
pub fn try_ewma_vol_scaled_returns<T: Real>(
    step_returns: &[T],
    lambda: f64,
) -> Result<(Vec<T>, T), ScenarioStressError> {
    TapeScope::rollback_on_err(|| {
        if !lambda.is_finite() || lambda <= 0.0 || lambda >= 1.0 {
            return Err(inv(format!("ewma_lambda {lambda} not in (0, 1)")));
        }
        let m = step_returns.len();
        if m == 0 {
            return Err(ScenarioStressError::InsufficientHistory(2, 1));
        }
        if step_returns.iter().any(|x| !x.all_lanes_finite()) {
            return Err(inv("non-finite EWMA returns"));
        }
        if step_returns.iter().all(|x| x.val() == 0.0) {
            return Ok((vec![T::zero(); m], T::zero()));
        }
        let vars = ewma_variance_path(step_returns, lambda);
        let cur = vars[m].sqrt();
        let mut scaled = Vec::with_capacity(m);
        for (t, &r) in step_returns.iter().enumerate() {
            let v = r * (cur / vars[t].sqrt());
            if !v.all_lanes_finite() {
                return Err(inv("non-finite EWMA return"));
            }
            scaled.push(v);
        }
        Ok((scaled, cur))
    })
}

fn apply_factor_vector(
    base: &MultiCurveMarketSnapshot,
    factors: &[f64],
) -> Result<MultiCurveMarketSnapshot, ScenarioStressError> {
    let mut out = base.clone();
    let mut c = 0usize;
    let mut cp = |dst: &mut [f64]| {
        dst.copy_from_slice(&factors[c..c + dst.len()]);
        c += dst.len();
    };
    out.curve_groups.iter_mut().for_each(|g| cp(&mut g.quotes));
    cp(&mut out.fx_spots);
    cp(&mut out.eq_spots);
    cp(&mut out.ir_lgm_alphas);
    cp(&mut out.fx_vols);
    cp(&mut out.eq_vols);
    cp(&mut out.correlations);
    out.validate()?;
    Ok(out)
}

fn pearson_corr(xs: &[f64], ys: &[f64]) -> Option<f64> {
    if xs.len() < 2 || xs.len() != ys.len() {
        return None;
    }
    let nf = xs.len() as f64;
    let (mx, my) = (xs.iter().sum::<f64>() / nf, ys.iter().sum::<f64>() / nf);
    let (mut cov, mut vx, mut vy) = (0.0, 0.0, 0.0);
    for (&x, &y) in xs.iter().zip(ys) {
        let (dx, dy) = (x - mx, y - my);
        (cov, vx, vy) = (cov + dx * dy, vx + dx * dx, vy + dy * dy);
    }
    let d = (vx * vy).sqrt();
    (d.is_finite() && d > 1e-15).then(|| (cov / d).clamp(-1.0, 1.0))
}

/// Historical scenario generator (`orea/scenario/historicalscenariogenerator.hpp`).
#[derive(Clone, Debug)]
pub struct HistoricalScenarioGenerator {
    base: MultiCurveMarketSnapshot,
    corr_offset: usize,
    base_factors: Vec<f64>,
    dates: Vec<Date>,
    hist_factors: Vec<Vec<f64>>,
    windows: Vec<(usize, usize)>,
    kinds: Vec<ScenarioReturnKind>,
    ewma_vars: Option<Vec<Vec<f64>>>,
    config: HistoricalScenarioConfig,
}

impl HistoricalScenarioGenerator {
    pub fn try_new(
        base: MultiCurveMarketSnapshot,
        dated: &[DatedMarketSnapshot],
        config: HistoricalScenarioConfig,
    ) -> Result<Self, ScenarioStressError> {
        base.validate()?;
        if config.mpor_steps == 0
            || config
                .ewma_lambda
                .is_some_and(|l| !l.is_finite() || l <= 0.0 || l >= 1.0)
        {
            return Err(inv("invalid mpor_steps or ewma_lambda"));
        }
        if dated.len() <= config.mpor_steps {
            return Err(ScenarioStressError::InsufficientHistory(
                config.mpor_steps + 1,
                dated.len(),
            ));
        }
        let layout = base.risk_factor_layout();
        let base_factors = snapshot_factor_vector(&base);
        let kinds: Vec<_> = (0..layout.total_factors)
            .map(|k| config.return_config.return_kind_for_factor(&layout, k))
            .collect();
        let check_vec = |vals: &[f64], ctx: &'static str| -> Result<(), ScenarioStressError> {
            for (&v, &kind) in vals.iter().zip(&kinds) {
                if !v.is_finite() {
                    return Err(inv("non-finite quote"));
                }
                if kind != ScenarioReturnKind::Absolute {
                    req_pos(v, kind, ctx)?;
                }
            }
            Ok(())
        };
        check_vec(&base_factors, "base quote")?;
        let mut dates = Vec::with_capacity(dated.len());
        let mut hist_factors = Vec::with_capacity(dated.len());
        for (i, e) in dated.iter().enumerate() {
            if i > 0 && e.date <= dated[i - 1].date {
                return Err(ScenarioStressError::UnsortedDates(
                    i,
                    dated[i - 1].date,
                    e.date,
                ));
            }
            if e.snapshot.risk_factor_layout() != layout {
                return Err(inv(format!("snapshot {i} layout mismatch")));
            }
            let q = snapshot_factor_vector(&e.snapshot);
            check_vec(&q, "historical quote")?;
            dates.push(e.date);
            hist_factors.push(q);
        }
        let (n_obs, m) = (dates.len(), config.mpor_steps);
        let step = match config.overlap_mode {
            WindowOverlapMode::Overlapping => 1,
            WindowOverlapMode::NonOverlapping => m,
        };
        let windows = (0..=n_obs - 1 - m)
            .step_by(step)
            .map(|s| (s, s + m))
            .collect();
        let ewma_vars = if let Some(lam) = config.ewma_lambda {
            let mut paths = Vec::with_capacity(kinds.len());
            for (k, &kind) in kinds.iter().enumerate() {
                let mut rets = Vec::with_capacity(n_obs - 1);
                for t in 0..n_obs - 1 {
                    rets.push(try_historical_return(
                        hist_factors[t][k],
                        hist_factors[t + 1][k],
                        kind,
                    )?);
                }
                paths.push(ewma_variance_path(&rets, lam));
            }
            Some(paths)
        } else {
            None
        };
        Ok(Self {
            base,
            corr_offset: layout.correlation_offset,
            base_factors,
            dates,
            hist_factors,
            windows,
            kinds,
            ewma_vars,
            config,
        })
    }

    pub fn num_scenarios(&self) -> usize {
        self.windows.len()
    }
    pub fn ewma_current_vols(&self) -> Option<Vec<f64>> {
        self.ewma_vars.as_ref().map(|vs| {
            vs.iter()
                .map(|p| p.last().copied().unwrap_or(0.0).sqrt())
                .collect()
        })
    }
    pub fn date_windows(&self) -> Vec<(Date, Date)> {
        self.windows
            .iter()
            .map(|&(s, e)| (self.dates[s], self.dates[e]))
            .collect()
    }

    pub fn generate_scenarios(
        &self,
    ) -> Result<Vec<GeneratedHistoricalScenario>, ScenarioStressError> {
        let (nf, m) = (self.base_factors.len(), self.config.mpor_steps as f64);
        let mut out = Vec::with_capacity(self.windows.len());
        for (scenario_index, &(si, ei)) in self.windows.iter().enumerate() {
            let (q0, q1) = (&self.hist_factors[si], &self.hist_factors[ei]);
            let (mut raw_returns, mut vol_scalings) =
                (Vec::with_capacity(nf), Vec::with_capacity(nf));
            let (mut vals, mut factor_shifts) = (Vec::with_capacity(nf), Vec::with_capacity(nf));
            for k in 0..nf {
                let r_raw = try_historical_return(q0[k], q1[k], self.kinds[k])?;
                let scale = self.ewma_vars.as_ref().map_or(1.0, |vp| {
                    let cur = vp[k].last().copied().unwrap_or(0.0).sqrt();
                    let sig = (vp[k][si..ei].iter().sum::<f64>() / m).sqrt();
                    if cur > 0.0 && sig.is_finite() && sig > 0.0 {
                        cur / sig
                    } else {
                        1.0
                    }
                });
                let mut v =
                    try_apply_historical_return(self.base_factors[k], r_raw, scale, self.kinds[k])?;
                if k >= self.corr_offset && self.config.clamp_correlations {
                    v = v.clamp(-1.0, 1.0);
                }
                raw_returns.push(r_raw);
                vol_scalings.push(scale);
                vals.push(v);
                factor_shifts.push(v - self.base_factors[k]);
            }
            out.push(GeneratedHistoricalScenario {
                scenario_index,
                start_date: self.dates[si],
                end_date: self.dates[ei],
                snapshot: apply_factor_vector(&self.base, &vals)?,
                raw_returns,
                vol_scalings,
                factor_shifts,
            });
        }
        Ok(out)
    }

    pub fn evaluate_portfolio_pnl(
        &self,
        dag: &mut MultiCurvePortfolioDag,
        trades: &[MultiCurveTrade],
        confidence: f64,
        worst_count: usize,
    ) -> Result<HistoricalSimulationReport, ScenarioStressError> {
        if !confidence.is_finite() || confidence <= 0.5 || confidence >= 1.0 {
            return Err(inv(format!("confidence {confidence} not in (0.5, 1)")));
        }
        let generated = self.generate_scenarios()?;
        let base = dag.evaluate_with_quote_hessian(trades, &self.base)?;
        let shifts: Vec<Vec<f64>> = generated.iter().map(|s| s.factor_shifts.clone()).collect();
        let taylor_pts = PnlExplainEngine::new().evaluate_historical_taylor_pnls(&base, &shifts)?;
        let (mut rows, mut full_pnls, mut taylor_pnls) = (Vec::new(), Vec::new(), Vec::new());
        let (mut s_abs, mut s_sq, mut s_full_sq, mut max_abs, mut max_idx, mut max_d_err) =
            (0.0, 0.0, 0.0, 0.0_f64, 0usize, 0.0_f64);
        for (s, tp) in generated.iter().zip(&taylor_pts) {
            let scenario_npv = dag.evaluate_portfolio(trades, &s.snapshot)?.total_npv;
            let full_reval_pnl = scenario_npv - base.total_npv;
            let err = full_reval_pnl - tp.total_taylor_pnl;
            if err.abs() > max_abs {
                (max_abs, max_idx) = (err.abs(), s.scenario_index);
            }
            s_abs += err.abs();
            s_sq += err * err;
            s_full_sq += full_reval_pnl * full_reval_pnl;
            max_d_err = max_d_err.max((full_reval_pnl - tp.first_order_delta_pnl).abs());
            full_pnls.push(full_reval_pnl);
            taylor_pnls.push(tp.total_taylor_pnl);
            rows.push(HistoricalScenarioPnlRow {
                scenario_index: s.scenario_index,
                start_date: s.start_date,
                end_date: s.end_date,
                scenario_npv,
                full_reval_pnl,
                first_order_delta_pnl: tp.first_order_delta_pnl,
                second_order_gamma_pnl: tp.second_order_gamma_pnl,
                taylor_pnl: tp.total_taylor_pnl,
                approximation_error: err,
            });
        }
        let n = rows.len() as f64;
        let hs_var = empirical_var(&full_pnls, confidence);
        let hs_es = empirical_expected_shortfall(&full_pnls, confidence);
        let taylor_var = empirical_var(&taylor_pnls, confidence);
        let taylor_es = empirical_expected_shortfall(&taylor_pnls, confidence);
        let (rmse, rms_full) = ((s_sq / n).sqrt(), (s_full_sq / n).sqrt());
        let mut worst = rows.clone();
        worst.sort_by(|a, b| {
            a.full_reval_pnl
                .total_cmp(&b.full_reval_pnl)
                .then(a.scenario_index.cmp(&b.scenario_index))
        });
        worst.truncate(worst_count.min(rows.len()));
        Ok(HistoricalSimulationReport {
            confidence,
            base_npv: base.total_npv,
            hs_var,
            hs_es,
            taylor_var,
            taylor_es,
            scenarios: rows,
            worst_scenarios: worst,
            diagnostics: TaylorApproximationDiagnostics {
                max_abs_error: max_abs,
                mean_abs_error: s_abs / n,
                rmse,
                relative_rmse: (rms_full > 1e-15).then_some(rmse / rms_full),
                correlation: pearson_corr(&full_pnls, &taylor_pnls),
                var_error: hs_var - taylor_var,
                es_error: hs_es - taylor_es,
                max_error_scenario_index: max_idx,
                max_abs_delta_only_error: max_d_err,
            },
        })
    }
}

// --- Part 2: ParStressScenarioConverter ---

#[derive(Clone, Copy, Debug)]
struct ZeroRatePillarHelper(usize, f64, f64);

impl ZeroRatePillarHelper {
    fn eval<T: Real>(&self, curves: &[DiscountCurve<T>], q: T) -> T {
        curves.get(self.0).map_or(T::from_f64(f64::NAN), |c| {
            c.discount_factor(self.1).ln().neg() / T::from_f64(self.1) - q
        })
    }
}

impl MultiCurveHelper for ZeroRatePillarHelper {
    fn curve_index(&self) -> usize {
        self.0
    }
    fn pillar_time(&self, _: Date) -> f64 {
        self.1
    }
    fn quote_value(&self) -> f64 {
        self.2
    }
    fn residual_curves(&self, c: &[DiscountCurve<f64>]) -> f64 {
        self.eval(c, self.2)
    }
    fn residual_curves_dual(&self, c: &[DiscountCurve<Dual<1>>]) -> Dual<1> {
        self.eval(c, Dual::from_value(self.2))
    }
    fn residual_curves_jet2(&self, c: &[DiscountCurve<Dual2<2>>], q: Dual2<2>) -> Option<Dual2<2>> {
        Some(self.eval(c, q))
    }
    fn boxed_multicurve_jet2(&self) -> Option<MultiCurveJet2Evaluator> {
        let this = *self;
        Some(Arc::new(move |c, q| this.eval(c, q)))
    }
}

const TIKHONOV_FB: ParJacobianRegularization = ParJacobianRegularization::Tikhonov {
    threshold: 1e-4,
    lambda: 1e-4,
};

fn vec_add(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(&x, &y)| x + y).collect()
}
fn vec_sub(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(&x, &y)| x - y).collect()
}
fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (&x, &y)| m.max((x - y).abs()))
}
fn with_tikhonov_fb<F>(f: F) -> Result<ZeroToParConverter, ScenarioStressError>
where
    F: Fn(ParJacobianRegularization) -> Result<ZeroToParConverter, ParSensitivityError>,
{
    Ok(f(ParJacobianRegularization::None).or_else(|_| f(TIKHONOV_FB))?)
}

fn zero_rate_group_spec(
    name: &str,
    g_idx: usize,
    curves: &[DiscountCurve<f64>],
) -> MultiCurveGroupSpec {
    let (mut instruments, mut quotes, mut reference_dates) = (Vec::new(), Vec::new(), Vec::new());
    for (ci, curve) in curves.iter().enumerate() {
        reference_dates.push(curve.reference_date);
        for (&t, &p) in curve.times.iter().zip(&curve.discounts) {
            let tag = ((g_idx as u64) << 40) ^ ((ci as u64) << 24) ^ canonical_f64_bits(t);
            let builder: CustomMultiCurveHelperBuilder = Arc::new(move |q| {
                q.is_finite()
                    .then(|| Arc::new(ZeroRatePillarHelper(ci, t, q)) as Arc<dyn MultiCurveHelper>)
                    .ok_or_else(|| "zero-rate quote must be finite".into())
            });
            instruments.push(MultiCurveInstrument::Custom { tag, builder });
            quotes.push(-p.ln() / t);
        }
    }
    MultiCurveGroupSpec {
        name: name.into(),
        num_curves: curves.len(),
        reference_dates,
        instruments,
        quotes,
        options: GlobalBootstrapOptions {
            accuracy: 1e-14,
            ..GlobalBootstrapOptions::default()
        },
    }
}

#[inline]
fn par_rate_to_market_quote(inst: &MultiCurveInstrument, par_rate: f64) -> f64 {
    match inst {
        MultiCurveInstrument::OvernightFuture { .. } => 100.0 * (1.0 - par_rate),
        _ => par_rate,
    }
}

#[inline]
fn par_shift_to_market_quote_shift(inst: &MultiCurveInstrument, par_shift: f64) -> f64 {
    match inst {
        MultiCurveInstrument::OvernightFuture { .. } => -100.0 * par_shift,
        _ => par_shift,
    }
}

fn map_ir_inst(
    inst: &MultiCurveInstrument,
    curves: &[DiscountCurve<f64>],
) -> Result<(ParCurveInstrument, usize, f64), ScenarioStressError> {
    use MultiCurveInstrument as M;
    let (par, ci, end, dc) = match inst {
        M::Deposit {
            curve_idx: c,
            start: s,
            end: e,
            day_counter: d,
        } => (
            ParCurveInstrument::deposit(*c, *s, *e, d.clone()),
            *c,
            *e,
            d,
        ),
        M::Fra {
            curve_idx: c,
            fixing_start: s,
            fixing_end: e,
            day_counter: d,
        } => (ParCurveInstrument::fra(*c, *s, *e, d.clone()), *c, *e, d),
        M::OisSwap {
            curve_idx: c,
            start: s,
            end: e,
            frequency: f,
            day_counter: d,
        } => (
            ParCurveInstrument::ois(*c, *s, *e, *f, d.clone()),
            *c,
            *e,
            d,
        ),
        M::DiscountedIrs {
            proj_idx,
            disc_idx,
            pillar_curve_idx,
            start,
            end,
            fixed_frequency,
            fixed_day_counter,
            float_frequency,
            float_day_counter,
            curve_day_counter,
        } => (
            ParCurveInstrument::Irs {
                proj_curve_idx: *proj_idx,
                disc_curve_idx: *disc_idx,
                start: *start,
                end: *end,
                fixed_frequency: *fixed_frequency,
                fixed_day_counter: fixed_day_counter.clone(),
                float_frequency: *float_frequency,
                float_day_counter: float_day_counter.clone(),
                curve_day_counter: curve_day_counter.clone(),
            },
            *pillar_curve_idx,
            *end,
            curve_day_counter.as_ref().unwrap_or(fixed_day_counter),
        ),
        M::TenorBasis {
            pillar_curve_idx,
            curve_a,
            curve_b,
            disc_idx,
            start,
            end,
            freq_a,
            freq_b,
            day_counter_a,
            day_counter_b,
            curve_day_counter,
        } => (
            ParCurveInstrument::TenorBasis {
                curve_a: *curve_a,
                curve_b: *curve_b,
                disc_curve_idx: *disc_idx,
                start: *start,
                end: *end,
                freq_a: *freq_a,
                freq_b: *freq_b,
                day_counter_a: day_counter_a.clone(),
                day_counter_b: day_counter_b.clone(),
                curve_day_counter: curve_day_counter.clone(),
            },
            *pillar_curve_idx,
            *end,
            curve_day_counter,
        ),
        M::OvernightFuture { curve_idx, helper } => (
            ParCurveInstrument::overnight_future(*curve_idx, helper.clone()),
            *curve_idx,
            helper.latest_relevant_date(),
            helper.curve_dc(),
        ),
        M::XccyBasisFloat {
            pillar_curve_idx,
            proj_curve_idx,
            start,
            end,
            frequency,
            accrual_dc,
            curve_dc,
        } => (
            ParCurveInstrument::XccyBasisFloat {
                disc_curve_idx: *pillar_curve_idx,
                proj_curve_idx: *proj_curve_idx,
                start: *start,
                end: *end,
                frequency: *frequency,
                accrual_dc: accrual_dc.clone(),
                curve_dc: curve_dc.clone(),
            },
            *pillar_curve_idx,
            *end,
            curve_dc,
        ),
        M::Custom { .. } => return Err(inv("unsupported IR instrument")),
    };
    let c = curves
        .get(ci)
        .ok_or_else(|| inv("curve_idx out of range"))?;
    let mat = dc.year_fraction(c.reference_date, end, None, None);
    if !mat.is_finite() || mat <= 0.0 {
        return Err(inv("par maturity <= 0"));
    }
    Ok((par, ci, mat))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ParShiftKind {
    #[default]
    Absolute,
    Relative,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ParCurveShock {
    Parallel(f64),
    Steepener {
        short_shift: f64,
        long_shift: f64,
    },
    Butterfly {
        wing_shift: f64,
        belly_shift: f64,
        belly_years: f64,
    },
    Twist {
        magnitude: f64,
        pivot_years: f64,
    },
    Custom(Vec<f64>),
}

/// Generic `<T: Real>` par shift vector $\Delta c^{\text{par}}$, wrapped in [`TapeScope::rollback_on_err`].
pub fn try_par_curve_shock_vector<T: Real>(
    shock: &ParCurveShock,
    mats: &[f64],
    base_rates: &[T],
    shift_kind: ParShiftKind,
) -> Result<Vec<T>, ScenarioStressError> {
    TapeScope::rollback_on_err(|| {
        if mats.is_empty()
            || base_rates.len() != mats.len()
            || mats.iter().any(|t| !t.is_finite() || *t <= 0.0)
            || base_rates.iter().any(|r| !r.all_lanes_finite())
        {
            return Err(inv("invalid par shock inputs"));
        }
        let (t_min, t_max) = mats
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &t| {
                (a.min(t), b.max(t))
            });
        let span = t_max - t_min;
        let frac = |num: f64, den: f64| (num / den.max(1e-12)).clamp(0.0, 1.0);
        let mut out = Vec::with_capacity(mats.len());
        for (i, (&t, &b)) in mats.iter().zip(base_rates).enumerate() {
            let r = match shock {
                ParCurveShock::Parallel(s) if s.is_finite() => *s,
                ParCurveShock::Steepener {
                    short_shift: s0,
                    long_shift: s1,
                } if s0.is_finite() && s1.is_finite() => {
                    let u = if span <= 1e-12 {
                        0.5
                    } else {
                        frac(t - t_min, span)
                    };
                    (1.0 - u) * s0 + u * s1
                }
                ParCurveShock::Butterfly {
                    wing_shift: w0,
                    belly_shift: b0,
                    belly_years: by,
                } if w0.is_finite() && b0.is_finite() && by.is_finite() && *by > 0.0 => {
                    let w = if span <= 1e-12 || (t - *by).abs() <= 1e-12 {
                        1.0
                    } else if t < *by {
                        frac(t - t_min, *by - t_min)
                    } else {
                        frac(t_max - t, t_max - *by)
                    };
                    (1.0 - w) * w0 + w * b0
                }
                ParCurveShock::Twist {
                    magnitude: mag,
                    pivot_years: piv,
                } if mag.is_finite() && piv.is_finite() && *piv > 0.0 => {
                    mag * ((t - *piv) / (t_max - *piv).abs().max((*piv - t_min).abs()).max(1e-12))
                }
                ParCurveShock::Custom(v) if v.len() == mats.len() && v[i].is_finite() => v[i],
                _ => return Err(inv("invalid par curve shock")),
            };
            let dc = match shift_kind {
                ParShiftKind::Absolute => T::from_f64(r),
                ParShiftKind::Relative => b * T::from_f64(r),
            };
            if !dc.all_lanes_finite() {
                return Err(inv("non-finite par shift"));
            }
            out.push(dc);
        }
        Ok(out)
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct ParCurveStressEntry {
    pub shock: ParCurveShock,
    pub shift_kind: ParShiftKind,
    pub target_curve_idx: Option<usize>,
}

impl ParCurveStressEntry {
    pub fn new(shock: ParCurveShock, shift_kind: ParShiftKind) -> Self {
        Self {
            shock,
            shift_kind,
            target_curve_idx: None,
        }
    }
    pub fn absolute(shock: ParCurveShock) -> Self {
        Self::new(shock, ParShiftKind::Absolute)
    }
    pub fn relative(shock: ParCurveShock) -> Self {
        Self::new(shock, ParShiftKind::Relative)
    }
    pub fn for_curve(mut self, c: usize) -> Self {
        self.target_curve_idx = Some(c);
        self
    }
}

/// FX spot stress shift (absolute delta or relative fractional shift).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ParSpotShock {
    Absolute(f64),
    Relative(f64),
}

impl ParSpotShock {
    pub fn apply(self, base: f64) -> Result<f64, ScenarioStressError> {
        let (shift, s) = match self {
            Self::Absolute(d) => (d, base + d),
            Self::Relative(r) => (r, base * (1.0 + r)),
        };
        if !shift.is_finite() || !s.is_finite() || s <= 0.0 {
            return Err(inv(format!("invalid stressed FX spot {s}")));
        }
        Ok(s)
    }
}

/// Named par stress scenario spanning IR curves, par CDS spreads, and FX spots.
#[derive(Clone, Debug, PartialEq)]
pub struct ParStressScenarioSpec {
    pub name: String,
    pub ir_group_shocks: BTreeMap<usize, ParCurveStressEntry>,
    pub credit_shocks: BTreeMap<String, ParCurveStressEntry>,
    pub fx_spot_shocks: BTreeMap<usize, ParSpotShock>,
}

impl ParStressScenarioSpec {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ir_group_shocks: BTreeMap::new(),
            credit_shocks: BTreeMap::new(),
            fx_spot_shocks: BTreeMap::new(),
        }
    }
    pub fn with_ir_shock(mut self, g: usize, e: ParCurveStressEntry) -> Self {
        self.ir_group_shocks.insert(g, e);
        self
    }
    pub fn with_ir_parallel(self, g: usize, s: f64) -> Self {
        self.with_ir_shock(g, ParCurveStressEntry::absolute(ParCurveShock::Parallel(s)))
    }
    pub fn with_credit_shock(mut self, name: impl Into<String>, e: ParCurveStressEntry) -> Self {
        self.credit_shocks.insert(name.into(), e);
        self
    }
    pub fn with_credit_parallel(self, name: impl Into<String>, s: f64) -> Self {
        self.with_credit_shock(
            name,
            ParCurveStressEntry::absolute(ParCurveShock::Parallel(s)),
        )
    }
    pub fn with_fx_shock(mut self, fx_idx: usize, shock: ParSpotShock) -> Self {
        self.fx_spot_shocks.insert(fx_idx, shock);
        self
    }
}

#[derive(Clone, Debug)]
pub enum CreditDiscountLink {
    SnapshotCurve {
        curve_group: usize,
        disc_curve_idx: usize,
    },
    Fixed(DiscountCurve<f64>),
}

#[derive(Clone, Debug)]
pub struct ParCreditCurveSpec {
    pub name: String,
    pub base_curve: SurvivalProbabilityCurve<f64>,
    pub discount_link: CreditDiscountLink,
    pub instruments: Vec<ParCdsInstrument>,
    pub pillar_kind: CreditZeroPillarKind,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParStressConversionConfig {
    pub bootstrap_tolerance: f64,
    pub max_iterations: usize,
    pub regularization: ParJacobianRegularization,
}

impl Default for ParStressConversionConfig {
    fn default() -> Self {
        Self {
            bootstrap_tolerance: 1e-13,
            max_iterations: 50,
            regularization: ParJacobianRegularization::default(),
        }
    }
}

/// Conversion diagnostics for an IR curve group or credit curve (Linearized vs Exact).
#[derive(Clone, Debug, PartialEq)]
pub struct ParCurveConversionResult {
    pub base_par_quotes: Vec<f64>,
    pub par_shifts: Vec<f64>,
    pub target_par_quotes: Vec<f64>,
    pub delta_zero_linearized: Vec<f64>,
    pub delta_zero_exact: Vec<f64>,
    pub linearized_implied_par: Vec<f64>,
    pub exact_implied_par: Vec<f64>,
    pub linearized_max_par_error: f64,
    pub exact_max_par_error: f64,
    pub exact_iterations: usize,
}

#[derive(Clone, Debug)]
pub struct ConvertedStressMarket {
    pub snapshot: MultiCurveMarketSnapshot,
    pub ir_curves: BTreeMap<usize, Vec<DiscountCurve<f64>>>,
    pub credit_curves: BTreeMap<String, SurvivalProbabilityCurve<f64>>,
}

impl ConvertedStressMarket {
    fn disc<'a>(
        &'a self,
        g: usize,
        d: usize,
        fb: &'a DiscountCurve<f64>,
    ) -> &'a DiscountCurve<f64> {
        self.ir_curves.get(&g).and_then(|v| v.get(d)).unwrap_or(fb)
    }
}

#[derive(Clone, Debug)]
pub struct ParStressConversionReport {
    pub scenario_name: String,
    pub linearized: ConvertedStressMarket,
    pub exact: ConvertedStressMarket,
    pub ir_conversions: BTreeMap<usize, ParCurveConversionResult>,
    pub credit_conversions: BTreeMap<String, ParCurveConversionResult>,
    pub fx_spot_shifts: BTreeMap<usize, f64>,
}

#[derive(Clone, Debug)]
pub struct ParStressPnlReport {
    pub scenario_name: String,
    pub base_npv: f64,
    pub exact_reval_npv: f64,
    pub exact_reval_pnl: f64,
    pub linearized_reval_npv: f64,
    pub linearized_reval_pnl: f64,
    pub par_delta_pnl: f64,
    pub par_gamma_pnl: f64,
    pub par_taylor_pnl: f64,
    pub par_to_zero_convexity_pnl: f64,
    pub exact_vs_taylor_error: f64,
    pub linearized_vs_exact_rel_diff: Option<f64>,
    pub taylor_vs_exact_rel_diff: Option<f64>,
    pub conversion: ParStressConversionReport,
}

#[derive(Clone, Debug)]
struct PreparedIrGroup {
    name: String,
    base_curves: Vec<DiscountCurve<f64>>,
    par_instruments: Vec<ParCurveInstrument>,
    maturities: Vec<f64>,
    instrument_curve_indices: Vec<usize>,
    converter: ZeroToParConverter,
}

#[derive(Clone, Debug)]
struct PreparedCreditCurve {
    base_curve: SurvivalProbabilityCurve<f64>,
    discount_link: CreditDiscountLink,
    base_discount: DiscountCurve<f64>,
    instruments: Vec<ParCdsInstrument>,
    pillar_kind: CreditZeroPillarKind,
    converter: ZeroToParConverter,
}

struct NewtonSolution<S> {
    x: Vec<f64>,
    state: S,
    values: Vec<f64>,
    max_err: f64,
    iterations: usize,
}

fn damped_newton_solve<S, F>(
    label: &str,
    mut x: Vec<f64>,
    targets: &[f64],
    cfg: &ParStressConversionConfig,
    cap_weights: Option<&[f64]>,
    mut eval: F,
) -> Result<NewtonSolution<S>, ScenarioStressError>
where
    F: FnMut(&[f64]) -> Result<(ZeroToParConverter, S), ScenarioStressError>,
{
    let (tol, max_iter, non_neg) = (
        cfg.bootstrap_tolerance,
        cfg.max_iterations,
        cap_weights.is_none(),
    );
    let l2 = |v: &[f64]| {
        v.iter()
            .zip(targets)
            .map(|(&a, &b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let fail = |msg: String, r: f64| ScenarioStressError::BootstrapFailed(label.into(), msg, r);
    let (mut conv, mut state) = eval(&x)?;
    for iter in 0..max_iter {
        let values = conv.base_par_rates().to_vec();
        let max_err = max_abs_diff(&values, targets);
        if max_err <= tol {
            return Ok(NewtonSolution {
                x,
                state,
                values,
                max_err,
                iterations: iter,
            });
        }
        let norm_res = l2(&values);
        let step = conv.convert_par_stress_to_zero_shifts(&vec_sub(targets, &values))?;
        let mut alpha = cap_weights.map_or(1.0, |ws| {
            let mx = step
                .iter()
                .zip(ws)
                .fold(0.0_f64, |m, (&s, &w)| m.max((s * w).abs()));
            if mx > 5.0 { 5.0 / mx } else { 1.0 }
        });
        let mut accepted = None;
        for _ in 0..32 {
            let cand: Vec<f64> = x
                .iter()
                .zip(&step)
                .map(|(&xi, &si)| {
                    if non_neg {
                        (xi + alpha * si).max(0.0)
                    } else {
                        xi + alpha * si
                    }
                })
                .collect();
            if let Ok((nc, ns)) = eval(&cand) {
                let cv = nc.base_par_rates();
                if max_abs_diff(cv, targets) <= tol || l2(cv) < (1.0 - 1e-4 * alpha) * norm_res {
                    accepted = Some((cand, nc, ns));
                    break;
                }
            }
            alpha *= 0.5;
        }
        let Some((nx, nc, ns)) = accepted else {
            return Err(fail("line search stalled".into(), max_err));
        };
        (x, conv, state) = (nx, nc, ns);
    }
    let values = conv.base_par_rates().to_vec();
    let max_err = max_abs_diff(&values, targets);
    if max_err <= tol {
        Ok(NewtonSolution {
            x,
            state,
            values,
            max_err,
            iterations: max_iter,
        })
    } else {
        Err(fail(format!("exceeded {max_iter} iters"), max_err))
    }
}

fn avg_hazards(c: &SurvivalProbabilityCurve<f64>) -> Vec<f64> {
    let (mut out, mut cum, mut prev) = (Vec::with_capacity(c.pillar_times.len()), 0.0, 0.0);
    for (&t, &h) in c.pillar_times.iter().zip(&c.hazard_rates) {
        cum += h * (t - prev);
        out.push(cum / t);
        prev = t;
    }
    out
}

fn finish_conv<S>(
    base_par_quotes: Vec<f64>,
    par_shifts: Vec<f64>,
    delta_zero_linearized: Vec<f64>,
    linearized_implied_par: Vec<f64>,
    delta_zero_exact: Vec<f64>,
    sol: NewtonSolution<S>,
) -> (S, ParCurveConversionResult) {
    let target_par_quotes = vec_add(&base_par_quotes, &par_shifts);
    let linearized_max_par_error = max_abs_diff(&linearized_implied_par, &target_par_quotes);
    let res = ParCurveConversionResult {
        base_par_quotes,
        par_shifts,
        target_par_quotes,
        delta_zero_linearized,
        delta_zero_exact,
        linearized_implied_par,
        exact_implied_par: sol.values,
        linearized_max_par_error,
        exact_max_par_error: sol.max_err,
        exact_iterations: sol.iterations,
    };
    (sol.state, res)
}

/// Par-to-zero stress scenario converter (`orea/engine/parstressscenarioconverter.hpp`).
#[derive(Clone, Debug)]
pub struct ParStressScenarioConverter {
    par_base_snapshot: MultiCurveMarketSnapshot,
    base_zero_snapshot: MultiCurveMarketSnapshot,
    ir_groups: BTreeMap<usize, PreparedIrGroup>,
    credit_curves: BTreeMap<String, PreparedCreditCurve>,
    config: ParStressConversionConfig,
}

impl ParStressScenarioConverter {
    /// Build a converter from a par-quoted [`MultiCurveMarketSnapshot`] and optional credit curves.
    pub fn from_snapshot(
        base_snapshot: MultiCurveMarketSnapshot,
        credit_specs: Vec<ParCreditCurveSpec>,
        config: ParStressConversionConfig,
    ) -> Result<Self, ScenarioStressError> {
        let all: Vec<usize> = (0..base_snapshot.curve_groups.len()).collect();
        Self::try_new(base_snapshot, &all, credit_specs, config)
    }

    /// Build a converter registering `ir_group_indices` from `base_snapshot` plus `credit_specs`.
    pub fn try_new(
        base_snapshot: MultiCurveMarketSnapshot,
        ir_group_indices: &[usize],
        credit_specs: Vec<ParCreditCurveSpec>,
        config: ParStressConversionConfig,
    ) -> Result<Self, ScenarioStressError> {
        if !config.bootstrap_tolerance.is_finite()
            || config.bootstrap_tolerance <= 0.0
            || config.bootstrap_tolerance > 1e-11
            || config.max_iterations == 0
        {
            return Err(inv("invalid tolerance or max_iterations"));
        }
        base_snapshot.validate()?;
        let mut dag = MultiCurvePortfolioDag::new();
        dag.evaluate_portfolio(&[], &base_snapshot)?;
        let (mut ir_groups, mut par_base, mut zero_base) =
            (BTreeMap::new(), base_snapshot.clone(), base_snapshot);
        for &g_idx in ir_group_indices {
            if g_idx >= par_base.curve_groups.len() || ir_groups.contains_key(&g_idx) {
                return Err(inv(format!("invalid/duplicate IR group {g_idx}")));
            }
            let curves = dag
                .cached_curve_group(g_idx)
                .ok_or(MultiCurvePortfolioError::CacheUnavailable)?
                .system
                .curves
                .clone();
            let g_spec = &par_base.curve_groups[g_idx];
            let (mut par_instruments, mut instrument_curve_indices, mut maturities) =
                (Vec::new(), Vec::new(), Vec::new());
            for inst in &g_spec.instruments {
                let (p, ci, m) = map_ir_inst(inst, &curves)?;
                par_instruments.push(p);
                instrument_curve_indices.push(ci);
                maturities.push(m);
            }
            let converter = ZeroToParConverter::from_discount_curves(
                &curves,
                &par_instruments,
                config.regularization,
            )?;
            let name = g_spec.name.clone();
            zero_base.curve_groups[g_idx] = zero_rate_group_spec(&name, g_idx, &curves);
            par_base.curve_groups[g_idx].quotes = par_base.curve_groups[g_idx]
                .instruments
                .iter()
                .zip(converter.base_par_rates())
                .map(|(inst, &r)| par_rate_to_market_quote(inst, r))
                .collect();
            par_base.curve_groups[g_idx].options = GlobalBootstrapOptions {
                accuracy: 1e-14,
                ..GlobalBootstrapOptions::default()
            };
            ir_groups.insert(
                g_idx,
                PreparedIrGroup {
                    name,
                    base_curves: curves,
                    par_instruments,
                    maturities,
                    instrument_curve_indices,
                    converter,
                },
            );
        }
        let mut credit_curves = BTreeMap::new();
        for cs in credit_specs {
            if credit_curves.contains_key(&cs.name) {
                return Err(inv(format!("duplicate credit '{}'", cs.name)));
            }
            let base_discount = match &cs.discount_link {
                CreditDiscountLink::SnapshotCurve {
                    curve_group: g,
                    disc_curve_idx: d,
                } => dag
                    .cached_curve_group(*g)
                    .and_then(|c| c.system.curves.get(*d))
                    .ok_or_else(|| inv("credit discount link out of range"))?
                    .clone(),
                CreditDiscountLink::Fixed(d) => d.clone(),
            };
            let converter = ZeroToParConverter::from_credit_curve(
                &cs.base_curve,
                &base_discount,
                &cs.instruments,
                cs.pillar_kind,
                config.regularization,
            )?;
            credit_curves.insert(
                cs.name,
                PreparedCreditCurve {
                    base_curve: cs.base_curve,
                    discount_link: cs.discount_link,
                    base_discount,
                    instruments: cs.instruments,
                    pillar_kind: cs.pillar_kind,
                    converter,
                },
            );
        }
        Ok(Self {
            par_base_snapshot: par_base,
            base_zero_snapshot: zero_base,
            ir_groups,
            credit_curves,
            config,
        })
    }

    pub fn par_base_snapshot(&self) -> &MultiCurveMarketSnapshot {
        &self.par_base_snapshot
    }
    pub fn base_zero_snapshot(&self) -> &MultiCurveMarketSnapshot {
        &self.base_zero_snapshot
    }
    pub fn ir_converter(&self, g: usize) -> Option<&ZeroToParConverter> {
        self.ir_groups.get(&g).map(|x| &x.converter)
    }
    pub fn credit_converter(&self, name: &str) -> Option<&ZeroToParConverter> {
        self.credit_curves.get(name).map(|x| &x.converter)
    }

    fn resolve_ir_shifts(
        g: &PreparedIrGroup,
        e: &ParCurveStressEntry,
    ) -> Result<Vec<f64>, ScenarioStressError> {
        let base = g.converter.base_par_rates();
        let Some(tc) = e.target_curve_idx else {
            return try_par_curve_shock_vector(&e.shock, &g.maturities, base, e.shift_kind);
        };
        let (mut idx, mut mats, mut sub) = (Vec::new(), Vec::new(), Vec::new());
        for (i, &c) in g.instrument_curve_indices.iter().enumerate() {
            if c == tc {
                idx.push(i);
                mats.push(g.maturities[i]);
                sub.push(base[i]);
            }
        }
        if idx.is_empty() {
            return Err(inv(format!("no instruments on curve {tc}")));
        }
        let dc = try_par_curve_shock_vector(&e.shock, &mats, &sub, e.shift_kind)?;
        let mut full = vec![0.0; base.len()];
        idx.iter().zip(dc).for_each(|(&i, s)| full[i] = s);
        Ok(full)
    }

    /// Convert `spec` into both Linearized Inverse-Jacobian and Exact Nonlinear Re-Bootstrapped markets.
    pub fn convert_scenario(
        &self,
        spec: &ParStressScenarioSpec,
    ) -> Result<ParStressConversionReport, ScenarioStressError> {
        let fx_len = self.base_zero_snapshot.fx_spots.len();
        if spec
            .ir_group_shocks
            .keys()
            .any(|g| !self.ir_groups.contains_key(g))
            || spec
                .credit_shocks
                .keys()
                .any(|n| !self.credit_curves.contains_key(n))
            || spec.fx_spot_shocks.keys().any(|&f| f >= fx_len)
        {
            return Err(inv("unknown IR group, credit curve, or FX index"));
        }
        let mut linearized = ConvertedStressMarket {
            snapshot: self.base_zero_snapshot.clone(),
            ir_curves: BTreeMap::new(),
            credit_curves: BTreeMap::new(),
        };
        let mut exact = linearized.clone();
        let (mut ir_conversions, mut credit_conversions) = (BTreeMap::new(), BTreeMap::new());
        let mut ir_dz_lin: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
        for (&g_idx, g) in &self.ir_groups {
            let base_pars = g.converter.base_par_rates().to_vec();
            let shifts = spec.ir_group_shocks.get(&g_idx).map_or_else(
                || Ok(vec![0.0; base_pars.len()]),
                |e| Self::resolve_ir_shifts(g, e),
            )?;
            let targets = vec_add(&base_pars, &shifts);
            let dz_lin = g.converter.convert_par_stress_to_zero_shifts(&shifts)?;
            ir_dz_lin.insert(g_idx, dz_lin.clone());
            let lin_curves = apply_zero_shifts_to_curves(&g.base_curves, &dz_lin)?;
            let lin_pars: Vec<f64> = g
                .par_instruments
                .iter()
                .map(|i| i.try_par_rate(&lin_curves))
                .collect::<Result<_, _>>()?;
            let times: Vec<f64> = g
                .base_curves
                .iter()
                .flat_map(|c| &c.times)
                .copied()
                .collect();
            let sol = damped_newton_solve(
                &format!("IR '{}'", g.name),
                dz_lin.clone(),
                &targets,
                &self.config,
                Some(&times),
                |dz| {
                    let cs = apply_zero_shifts_to_curves(&g.base_curves, dz)?;
                    let cv = with_tikhonov_fb(|r| {
                        ZeroToParConverter::from_discount_curves(&cs, &g.par_instruments, r)
                    })?;
                    Ok((cv, cs))
                },
            )?;
            let dz_ex = sol.x.clone();
            let base_z = &self.base_zero_snapshot.curve_groups[g_idx].quotes;
            linearized.snapshot.curve_groups[g_idx].quotes = vec_add(base_z, &dz_lin);
            exact.snapshot.curve_groups[g_idx].quotes = vec_add(base_z, &dz_ex);
            let (ex_curves, res) = finish_conv(base_pars, shifts, dz_lin, lin_pars, dz_ex, sol);
            linearized.ir_curves.insert(g_idx, lin_curves);
            exact.ir_curves.insert(g_idx, ex_curves);
            ir_conversions.insert(g_idx, res);
        }
        let mut fx_spot_shifts = BTreeMap::new();
        for (&fx_idx, &shock) in &spec.fx_spot_shocks {
            let base_spot = self.base_zero_snapshot.fx_spots[fx_idx];
            let stressed = shock.apply(base_spot)?;
            linearized.snapshot.fx_spots[fx_idx] = stressed;
            exact.snapshot.fx_spots[fx_idx] = stressed;
            fx_spot_shifts.insert(fx_idx, stressed - base_spot);
        }
        linearized.snapshot.validate()?;
        exact.snapshot.validate()?;
        for (name, c) in &self.credit_curves {
            let (ld, ed) = match &c.discount_link {
                CreditDiscountLink::SnapshotCurve {
                    curve_group: g,
                    disc_curve_idx: d,
                } => (
                    linearized.disc(*g, *d, &c.base_discount),
                    exact.disc(*g, *d, &c.base_discount),
                ),
                CreditDiscountLink::Fixed(_) => (&c.base_discount, &c.base_discount),
            };
            let base_s = c.converter.base_par_rates().to_vec();
            let mats: Vec<f64> = c
                .instruments
                .iter()
                .map(|i| *i.payment_times.last().unwrap_or(&0.0))
                .collect();
            let shifts = spec.credit_shocks.get(name).map_or_else(
                || Ok(vec![0.0; base_s.len()]),
                |e| try_par_curve_shock_vector(&e.shock, &mats, &base_s, e.shift_kind),
            )?;
            let targets = vec_add(&base_s, &shifts);
            if targets.iter().any(|s| !s.is_finite() || *s < 0.0) {
                return Err(inv(format!("negative target CDS spread on '{name}'")));
            }
            let mut rhs = shifts.clone();
            if let CreditDiscountLink::SnapshotCurve {
                curve_group: g,
                disc_curve_idx: d,
            } = &c.discount_link
                && let (Some(g_spec), Some(dz_grp)) = (self.ir_groups.get(g), ir_dz_lin.get(g))
                && *d < g_spec.base_curves.len()
            {
                let off: usize = g_spec.base_curves[..*d]
                    .iter()
                    .map(|crv| crv.times.len())
                    .sum();
                let base_dc = &g_spec.base_curves[*d];
                let dz_d = &dz_grp[off..off + base_dc.times.len()];
                if dz_d.iter().any(|&z| z != 0.0) {
                    let seed = Dual::<1>::variable(0.0, 0);
                    let dfs_d1: Vec<Dual<1>> = base_dc
                        .times
                        .iter()
                        .zip(&base_dc.discounts)
                        .zip(dz_d)
                        .map(|((&t, &p), &dz)| Dual::<1>::from_f64(p) - seed * (t * p * dz))
                        .collect();
                    let disc_d1 = DiscountCurve::try_new(
                        base_dc.reference_date,
                        base_dc.times.clone(),
                        dfs_d1,
                    )
                    .map_err(|e| ParSensitivityError::Curve(e.to_string()))?;
                    let cred_d0 = SurvivalProbabilityCurve::try_new(
                        c.base_curve.reference_date,
                        c.base_curve.pillar_times.clone(),
                        c.base_curve
                            .hazard_rates
                            .iter()
                            .map(|&h| Dual::<1>::from_f64(h))
                            .collect(),
                    )
                    .map_err(|e| ScenarioStressError::Credit(e.to_string()))?;
                    for (i, inst) in c.instruments.iter().enumerate() {
                        rhs[i] -= inst.try_par_spread(&disc_d1, &cred_d0)?.d[0];
                    }
                }
            }
            let dh_lin = c.converter.convert_par_stress_to_zero_shifts(&rhs)?;
            let lin_curve =
                apply_hazard_shifts_to_credit_curve(&c.base_curve, &dh_lin, c.pillar_kind)?;
            let lin_s: Vec<f64> = c
                .instruments
                .iter()
                .map(|i| i.try_par_spread(ld, &lin_curve))
                .collect::<Result<_, _>>()?;
            let x0: Vec<f64> = lin_curve
                .hazard_rates
                .iter()
                .zip(&targets)
                .map(|(&h, &t)| match (t == 0.0, h > 0.0) {
                    (true, _) => 0.0,
                    (_, true) => h,
                    (_, false) => 1e-8,
                })
                .collect();
            let pk = CreditZeroPillarKind::PiecewiseHazardRate;
            let sol = damped_newton_solve(
                &format!("credit '{name}'"),
                x0,
                &targets,
                &self.config,
                None,
                |lam| {
                    let cr = SurvivalProbabilityCurve::try_new(
                        c.base_curve.reference_date,
                        c.base_curve.pillar_times.clone(),
                        lam.to_vec(),
                    )
                    .map_err(|e| ScenarioStressError::Credit(e.to_string()))?;
                    let cv = with_tikhonov_fb(|r| {
                        ZeroToParConverter::from_credit_curve(&cr, ed, &c.instruments, pk, r)
                    })?;
                    Ok((cv, cr))
                },
            )?;
            let dh_ex = if c.pillar_kind == CreditZeroPillarKind::PiecewiseHazardRate {
                vec_sub(&sol.x, &c.base_curve.hazard_rates)
            } else {
                vec_sub(&avg_hazards(&sol.state), &avg_hazards(&c.base_curve))
            };
            let (ex_curve, res) = finish_conv(base_s, shifts, dh_lin, lin_s, dh_ex, sol);
            linearized.credit_curves.insert(name.clone(), lin_curve);
            exact.credit_curves.insert(name.clone(), ex_curve);
            credit_conversions.insert(name.clone(), res);
        }
        Ok(ParStressConversionReport {
            scenario_name: spec.name.clone(),
            linearized,
            exact,
            ir_conversions,
            credit_conversions,
            fx_spot_shifts,
        })
    }

    pub fn evaluate_stress_pnl(
        &self,
        dag: &mut MultiCurvePortfolioDag,
        trades: &[MultiCurveTrade],
        spec: &ParStressScenarioSpec,
    ) -> Result<ParStressPnlReport, ScenarioStressError> {
        Ok(self
            .evaluate_stress_scenarios(dag, trades, std::slice::from_ref(spec))?
            .remove(0))
    }

    pub fn evaluate_stress_scenarios(
        &self,
        dag: &mut MultiCurvePortfolioDag,
        trades: &[MultiCurveTrade],
        specs: &[ParStressScenarioSpec],
    ) -> Result<Vec<ParStressPnlReport>, ScenarioStressError> {
        let par_base = dag.evaluate_with_quote_hessian(trades, &self.par_base_snapshot)?;
        let (base_npv, engine) = (par_base.total_npv, PnlExplainEngine::new());
        let mut reports = Vec::with_capacity(specs.len());
        for spec in specs {
            let conversion = self.convert_scenario(spec)?;
            let exact_reval_npv = dag
                .evaluate_portfolio(trades, &conversion.exact.snapshot)?
                .total_npv;
            let linearized_reval_npv = dag
                .evaluate_portfolio(trades, &conversion.linearized.snapshot)?
                .total_npv;
            let mut dq = vec![0.0; par_base.layout.total_factors];
            for (&g, c) in &conversion.ir_conversions {
                let range = par_base.layout.curve_quote_range(g);
                let insts = &self.par_base_snapshot.curve_groups[g].instruments;
                for ((dst, inst), &shift) in dq[range].iter_mut().zip(insts).zip(&c.par_shifts) {
                    *dst = par_shift_to_market_quote_shift(inst, shift);
                }
            }
            for (&fx_idx, &shift) in &conversion.fx_spot_shifts {
                dq[par_base.layout.fx_spot_index(fx_idx)] = shift;
            }
            let tp = engine.evaluate_historical_taylor_pnls(&par_base, &[dq])?[0];
            let (ex_pnl, lin_pnl) = (exact_reval_npv - base_npv, linearized_reval_npv - base_npv);
            let (conv_pnl, err_t, denom) =
                (ex_pnl - lin_pnl, ex_pnl - tp.total_taylor_pnl, ex_pnl.abs());
            reports.push(ParStressPnlReport {
                scenario_name: spec.name.clone(),
                base_npv,
                exact_reval_npv,
                exact_reval_pnl: ex_pnl,
                linearized_reval_npv,
                linearized_reval_pnl: lin_pnl,
                par_delta_pnl: tp.first_order_delta_pnl,
                par_gamma_pnl: tp.second_order_gamma_pnl,
                par_taylor_pnl: tp.total_taylor_pnl,
                par_to_zero_convexity_pnl: conv_pnl,
                exact_vs_taylor_error: err_t,
                linearized_vs_exact_rel_diff: (denom > 1e-15).then_some(conv_pnl.abs() / denom),
                taylor_vs_exact_rel_diff: (denom > 1e-15).then_some(err_t.abs() / denom),
                conversion,
            });
        }
        Ok(reports)
    }
}
