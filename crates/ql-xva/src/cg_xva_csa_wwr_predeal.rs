//! Collateralized MPoR-CSA (`ColVA`), Correlated `CrLgm1f` Stochastic-Credit WWR/RWR,
//! Pathwise SA-CCR `KVA`, Single-Pass Pykhtin–Rosen Euler Trade Allocation, Cached
//! Pre-Deal Incremental $\Delta\mathrm{XVA}$, and KKT-IFT Compression for
//! [`crate::cg_xva_sensi::CgXvaEngine`] across Generic `<T: Real>` and 8-Lane SIMD AAD
//! (`ArenaTape<F64x8>`).

use crate::cam_amc_cube::{BermudanSettlement, CamAmcCubeError, nearest_time_index, same_sim_time};
use crate::cg_xva_checkpoint::{
    BermudanFoldedOmegas, CgXvaParPullback, CgXvaParQuoteSensitivities, PropagatorVolJacobians,
    fold_bermudan_cotangents_f64, validate_pullback,
};
use crate::cg_xva_extensions::{
    CgXvaExtendedGradientBundle, CgXvaMarketExtensions, CgXvaParSwaptionVegaReport,
    CgXvaSwaptionVegaParCurrencySpec, LinearizedScalar, TradeEvalPrecomp, TradeVolJacEntry,
    VolParamLayout, build_curves_and_cam_ext, build_curves_and_cam_ext_with_flat_vols_and_corr,
    collect_cam_knots, compute_prefix_vol_corr_jacobians_ext, impl_pullback_methods,
    integrate_gl16_piecewise, lift_ext_dual, lift_market_dual, max_ir_rate_scale,
};
use crate::cg_xva_sensi::{
    CashflowWindow, CgSimulationGrid, CgXvaConfig, CgXvaEngine, CgXvaHazardCurveSpec,
    CgXvaMarketInputs, CgXvaTradeSpec, FittedBermudanPolicy, MvaDimMode, Q_99,
    accumulate_discounted_exposure, build_sim_grid, center_dim_samples, clean_pnl,
    closeout_exposure, eval_conditional_regression_dim_weighted_generic,
    eval_frozen_policy_on_states, eval_trade_at_ext, eval_trade_cashflows_in_interval_ext,
    eval_vanilla_swap_cashflows_in_interval, fit_conditional_dim_regression_weighted_f64,
    fit_single_bermudan_policy, gaussian_dim, primal_market, raw_sim_times, signed_default_mass,
    time_tol, validate_cg_inputs_ext,
};
use crate::cg_xva_simd_aad::{
    CgXvaSimdAadDiagnostics, SimdPass2CoreConfig, SimdPass2MetricWeights, run_pass2_simd_core,
};
use crate::cube::path_buffer;
use crate::metrics::ExposureSum;
use ql_ad::{
    BoxEqualityQpSpec, Dual, Jet2Term, KktQpIftError, Real, ScaledJetCoeff, SimdTapeScope,
    TapeScope, try_solve_box_equality_qp_ift,
};
use ql_curves::{YieldTermStructure, ZeroCurve};
use ql_math::sample_moments::OrderedSum;
use ql_models::CrossAssetModel;

const EULER_ZERO_TOL: f64 = 1e-12;
const DUAL_BATCH: usize = 8;

#[inline]
fn map_v<A, B>(s: &[A], f: impl FnMut(&A) -> B) -> Vec<B> {
    s.iter().map(f).collect()
}
#[inline]
fn vals<T: Real>(s: &[T]) -> Vec<f64> {
    map_v(s, |x| x.val())
}
#[inline]
fn sub_v(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(&x, &y)| x - y).collect()
}
#[inline]
fn add_v(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(&x, &y)| x + y).collect()
}
#[inline]
fn z_buf<T: Real>(n: usize, on: bool) -> Vec<T> {
    vec![T::zero(); if on { n } else { 0 }]
}
#[inline]
fn cfg_err(msg: impl Into<String>) -> CamAmcCubeError {
    CamAmcCubeError::InvalidConfiguration(msg.into())
}
#[inline]
fn nf_err(msg: impl Into<String>) -> CamAmcCubeError {
    CamAmcCubeError::NonFiniteValue(msg.into())
}

macro_rules! set_fn {
    ($m:ident, $f:ident, $ty:ty) => {
        pub fn $m(mut self, v: $ty) -> Self {
            self.$f = v;
            self
        }
    };
}
macro_rules! ref_getters {
    ($($m:ident -> $rt:ty : $($f:ident).+;)+) => {
        $(pub fn $m(&self) -> &$rt { &self.$($f).+ })+
    };
}

// Public Specifications & Reports

/// Pathwise MPoR bilateral Variation-Margin CSA specification (Andersen–Pykhtin–Sokol 2017)
/// with `ColVA` remuneration spread and optional $C^2$ smoothstep MTA gate for pathwise AAD.
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaCsaSpec<T: Real = f64> {
    pub mpor_steps: usize,
    pub threshold_call: T,
    pub threshold_post: T,
    pub mta_call: T,
    pub mta_post: T,
    pub independent_amount: T,
    pub csa_spread: T,
    pub mta_smooth_eps: f64,
    pub include_mpor_cashflow_gap: bool,
}

impl<T: Real> CgXvaCsaSpec<T> {
    pub fn zero_threshold(mpor_steps: usize) -> Self {
        let z = T::zero();
        Self {
            mpor_steps,
            threshold_call: z,
            threshold_post: z,
            mta_call: z,
            mta_post: z,
            independent_amount: z,
            csa_spread: z,
            mta_smooth_eps: 0.0,
            include_mpor_cashflow_gap: true,
        }
    }
    pub fn with_thresholds(mut self, call: T, post: T) -> Self {
        (self.threshold_call, self.threshold_post) = (call, post);
        self
    }
    pub fn with_mtas(mut self, call: T, post: T) -> Self {
        (self.mta_call, self.mta_post) = (call, post);
        self
    }
    set_fn!(with_independent_amount, independent_amount, T);
    set_fn!(with_csa_spread, csa_spread, T);
    set_fn!(with_mta_smooth_eps, mta_smooth_eps, f64);
    set_fn!(with_mpor_cashflow_gap, include_mpor_cashflow_gap, bool);
    fn validate(&self) -> Result<(), CamAmcCubeError> {
        let p = [
            self.threshold_call,
            self.threshold_post,
            self.mta_call,
            self.mta_post,
            self.independent_amount,
            self.csa_spread,
        ];
        if p.iter().any(|v| !v.all_lanes_finite()) {
            return Err(nf_err("CgXvaCsaSpec"));
        }
        let e = self.mta_smooth_eps;
        if p[..4].iter().any(|v| v.val() < 0.0) || !e.is_finite() || e < 0.0 {
            return Err(cfg_err("invalid CgXvaCsaSpec"));
        }
        Ok(())
    }
}

/// Correlated `CrLgm1f` stochastic-credit WWR/RWR binding (Brigo–Morini–Pallavicini 2013).
///
/// Marginal survival probabilities $S_{c,0}(t_m), S_{b,0}(t_m)$ are read from
/// `market.cpty_hazard` / `market.own_hazard`, while `extensions.credit_factors[k]`
/// supplies the stochastic `CrLgm1f` mean-reversion, volatility, and correlation
/// structure with IR/FX factors. When both indices are set they must refer to distinct
/// obligor factors (`cpty_cr_idx != own_cr_idx`).
///
/// The Gaussian credit process allows negative intensities. A path's survival
/// weight can rise or exceed one, and signed default increments can make
/// aggregate CVA or DVA negative. Check these weights when choosing credit
/// volatility and correlation. Clipping would change the calibrated marginals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CgXvaWwrSpec {
    pub cpty_cr_idx: Option<usize>,
    pub own_cr_idx: Option<usize>,
}

impl CgXvaWwrSpec {
    pub fn none() -> Self {
        Self::default()
    }
    pub fn counterparty_only(c: usize) -> Self {
        Self {
            cpty_cr_idx: Some(c),
            own_cr_idx: None,
        }
    }
    pub fn bilateral(c: usize, o: usize) -> Self {
        Self {
            cpty_cr_idx: Some(c),
            own_cr_idx: Some(o),
        }
    }
    #[inline]
    pub fn is_active(&self) -> bool {
        self.cpty_cr_idx.is_some() || self.own_cr_idx.is_some()
    }
}

/// Per-trade supervisory add-on specification for pathwise SA-CCR `KVA`.
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaKvaTradeAddonSpec {
    pub maturity: f64,
    pub effective_notional: f64,
    pub supervisory_factor: f64,
    pub use_supervisory_duration: bool,
}

impl CgXvaKvaTradeAddonSpec {
    /// Derives a Basel III CRE52 SA-CCR add-on spec directly from a [`CgXvaTradeSpec`].
    pub fn from_trade<T: Real>(trade: &CgXvaTradeSpec, mkt: &CgXvaMarketInputs<T>) -> Self {
        addon_from_trade_with_fx(trade, mkt, None).0
    }
    /// Derives a Basel III CRE52 SA-CCR add-on spec using market extensions (e.g. inflation
    /// currency bindings for foreign-currency `Zciis` trades).
    pub fn from_trade_with_extensions<T: Real>(
        trade: &CgXvaTradeSpec,
        mkt: &CgXvaMarketInputs<T>,
        ext: &CgXvaMarketExtensions<T>,
    ) -> Self {
        addon_from_trade_with_fx(trade, mkt, Some(ext)).0
    }
    pub(crate) fn validate(&self, label: &str) -> Result<(), CamAmcCubeError> {
        let a = [
            self.maturity,
            self.effective_notional,
            self.supervisory_factor,
        ];
        if a.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err(cfg_err(format!("{label}: invalid add-on")));
        }
        Ok(())
    }
    pub(crate) fn addon_at(&self, t_m: f64, margined: bool, mpor_y: f64) -> f64 {
        if t_m >= self.maturity - time_tol(self.maturity) {
            return 0.0;
        }
        let tau = (self.maturity - t_m).max(1e-8);
        let sd = if self.use_supervisory_duration {
            (1.0 - (-0.05 * tau).exp()) / 0.05
        } else {
            1.0
        };
        let mf_u = tau.clamp(10.0 / 252.0, 1.0).sqrt();
        let mf = if margined {
            mf_u.min(1.5 * mpor_y.max(10.0 / 252.0).sqrt())
        } else {
            mf_u
        };
        self.supervisory_factor * self.effective_notional * sd * mf
    }
}

/// Pathwise SA-CCR + CVA capital valuation adjustment (`KVA`) specification.
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaKvaSpec<T: Real = f64> {
    pub hurdle_rate: T,
    pub capital_ratio: T,
    pub ccr_risk_weight: T,
    pub cva_risk_weight: T,
    pub alpha: f64,
    pub trade_addons: Vec<CgXvaKvaTradeAddonSpec>,
    pub capital_funding_spread: T,
}

impl<T: Real> CgXvaKvaSpec<T> {
    pub fn new(hurdle_rate: T, capital_ratio: T, ccr_risk_weight: T, cva_risk_weight: T) -> Self {
        Self {
            hurdle_rate,
            capital_ratio,
            ccr_risk_weight,
            cva_risk_weight,
            alpha: 1.4,
            trade_addons: Vec::new(),
            capital_funding_spread: T::zero(),
        }
    }
    set_fn!(with_alpha, alpha, f64);
    set_fn!(with_trade_addons, trade_addons, Vec<CgXvaKvaTradeAddonSpec>);
    set_fn!(with_capital_funding_spread, capital_funding_spread, T);
    fn validate(&self, n_tr: usize) -> Result<(), CamAmcCubeError> {
        let p = [
            self.hurdle_rate,
            self.capital_ratio,
            self.ccr_risk_weight,
            self.cva_risk_weight,
            self.capital_funding_spread,
        ];
        if p.iter().any(|v| !v.all_lanes_finite()) {
            return Err(nf_err("CgXvaKvaSpec"));
        }
        if p[..4].iter().any(|v| v.val() < 0.0) || !self.alpha.is_finite() || self.alpha < 0.0 {
            return Err(cfg_err("invalid CgXvaKvaSpec"));
        }
        if !self.trade_addons.is_empty() && self.trade_addons.len() != n_tr {
            return Err(cfg_err("KVA trade_addons length mismatch"));
        }
        for (i, a) in self.trade_addons.iter().enumerate() {
            a.validate(&format!("kva[{i}]"))?;
        }
        Ok(())
    }
}

/// Unified options bundle for enhanced CG-XVA valuation, 8-lane SIMD AAD, and pre-deal caching.
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaEnhancedOptions<T: Real = f64> {
    pub csa: Option<CgXvaCsaSpec<T>>,
    pub wwr: CgXvaWwrSpec,
    pub kva: Option<CgXvaKvaSpec<T>>,
    pub compute_euler_allocation: bool,
    pub compute_correlation_sensitivities: bool,
}

impl<T: Real> Default for CgXvaEnhancedOptions<T> {
    fn default() -> Self {
        Self {
            csa: None,
            wwr: CgXvaWwrSpec::default(),
            kva: None,
            compute_euler_allocation: false,
            compute_correlation_sensitivities: false,
        }
    }
}

impl<T: Real> CgXvaEnhancedOptions<T> {
    pub fn with_csa(mut self, csa: CgXvaCsaSpec<T>) -> Self {
        self.csa = Some(csa);
        self
    }
    pub fn with_wwr(mut self, wwr: CgXvaWwrSpec) -> Self {
        self.compute_correlation_sensitivities |= wwr.is_active();
        self.wwr = wwr;
        self
    }
    pub fn with_kva(mut self, kva: CgXvaKvaSpec<T>) -> Self {
        self.kva = Some(kva);
        self
    }
    set_fn!(with_euler_allocation, compute_euler_allocation, bool);
    set_fn!(
        with_correlation_sensitivities,
        compute_correlation_sensitivities,
        bool
    );
    fn validate<M: Real>(
        &self,
        ext: &CgXvaMarketExtensions<M>,
        n_tr: usize,
    ) -> Result<(), CamAmcCubeError> {
        if let Some(csa) = &self.csa {
            csa.validate()?;
        }
        let n_cr = ext.credit_factors.len();
        if self.wwr.cpty_cr_idx.is_some_and(|i| i >= n_cr)
            || self.wwr.own_cr_idx.is_some_and(|i| i >= n_cr)
        {
            return Err(cfg_err("wwr credit factor out of range"));
        }
        if let (Some(c), Some(o)) = (self.wwr.cpty_cr_idx, self.wwr.own_cr_idx)
            && c == o
        {
            return Err(cfg_err(
                "wwr cpty_cr_idx and own_cr_idx must refer to distinct credit factors",
            ));
        }
        if let Some(kva) = &self.kva {
            kva.validate(n_tr)?;
        }
        Ok(())
    }
    fn need_cf_date(&self) -> bool {
        self.csa
            .as_ref()
            .is_some_and(|c| c.include_mpor_cashflow_gap && c.mpor_steps == 0)
    }
}

/// Single-pass Pykhtin–Rosen Euler trade allocation with exact conservation $\sum_i \mathrm{XVA}_i = \mathrm{XVA}_{\text{NS}}$.
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaTradeEulerAllocation<T: Real = f64> {
    pub trade_index: usize,
    pub t0_mtm: T,
    pub allocated_epe: Vec<T>,
    pub allocated_ene: Vec<T>,
    pub cva: T,
    pub dva: T,
    pub fca: T,
    pub fba: T,
    pub colva: T,
    pub mva: T,
    pub kva: T,
    pub total_xva: T,
}

/// Complete enhanced valuation report with MPoR-CSA `ColVA`, WWR, pathwise SA-CCR `KVA`, and Euler allocations.
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaEnhancedValuation<T: Real = f64> {
    pub exposure_times: Vec<f64>,
    pub discounted_epe: Vec<T>,
    pub discounted_ene: Vec<T>,
    pub expected_collateral: Vec<T>,
    pub dynamic_im_profile: Vec<T>,
    pub expected_rwa_profile: Vec<T>,
    pub t0_mtm: T,
    pub cva: T,
    pub dva: T,
    pub fca: T,
    pub fba: T,
    pub colva: T,
    pub mva: T,
    pub kva: T,
    pub total_xva: T,
    pub trade_allocations: Vec<CgXvaTradeEulerAllocation<T>>,
}

macro_rules! impl_grad_struct {
    ($(#[$meta:meta])* pub struct $name:ident { $(pub $f:ident : f64),+ $(,)? }) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, Default, PartialEq)]
        pub struct $name { $(pub $f: f64),+ }
        impl $name {
            fn all_finite(&self) -> bool { [$(self.$f),+].iter().all(|x| x.is_finite()) }
            fn sub(&self, r: &Self) -> Self { Self { $($f: self.$f - r.$f),+ } }
        }
    };
}

impl_grad_struct!(
    /// Reverse-mode AAD sensitivities wrt [`CgXvaCsaSpec`] parameters.
    pub struct CgXvaCsaGradients {
        pub d_threshold_call: f64,
        pub d_threshold_post: f64,
        pub d_mta_call: f64,
        pub d_mta_post: f64,
        pub d_independent_amount: f64,
        pub d_csa_spread: f64,
    }
);

impl_grad_struct!(
    /// Reverse-mode AAD sensitivities wrt [`CgXvaKvaSpec`] parameters.
    pub struct CgXvaKvaGradients {
        pub d_hurdle_rate: f64,
        pub d_capital_ratio: f64,
        pub d_ccr_risk_weight: f64,
        pub d_cva_risk_weight: f64,
        pub d_capital_funding_spread: f64,
    }
);

/// Enhanced AAD gradient bundle extending [`CgXvaExtendedGradientBundle`] with correlation, CSA, and KVA adjoints.
///
/// For `i != j`, `d_correlation[i][j] == d_correlation[j][i]` stores the total symmetric
/// sensitivity $d\mathrm{XVA}/d\rho_{ij}$ (sum over upper-triangular pairs `i < j` when
/// forming a directional derivative $\sum_{i < j} (d\mathrm{XVA}/d\rho_{ij})\,\Delta\rho_{ij}$).
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaEnhancedGradientBundle {
    pub ext: CgXvaExtendedGradientBundle,
    pub d_correlation: Vec<Vec<f64>>,
    pub csa: CgXvaCsaGradients,
    pub kva: CgXvaKvaGradients,
}

/// Complete enhanced valuation, 8-lane SIMD AAD gradients, and optional par-quote & par-swaption vega pullbacks.
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaEnhancedSimdAadReport {
    pub valuation: CgXvaEnhancedValuation<f64>,
    pub cva_gradients: CgXvaEnhancedGradientBundle,
    pub total_xva_gradients: CgXvaEnhancedGradientBundle,
    pub t0_mtm_gradients: CgXvaEnhancedGradientBundle,
    pub par_quote_sensitivities: Option<CgXvaParQuoteSensitivities>,
    pub par_swaption_vegas: Option<CgXvaParSwaptionVegaReport>,
    pub diagnostics: CgXvaSimdAadDiagnostics,
}

/// Incremental pre-deal valuation $\Delta\mathrm{XVA} = \mathrm{XVA}(\text{base}\cup\text{deal}) - \mathrm{XVA}(\text{base})$.
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaIncrementalValuation {
    pub base: CgXvaEnhancedValuation<f64>,
    pub combined: CgXvaEnhancedValuation<f64>,
    pub delta_t0_mtm: f64,
    pub delta_cva: f64,
    pub delta_dva: f64,
    pub delta_fca: f64,
    pub delta_fba: f64,
    pub delta_colva: f64,
    pub delta_mva: f64,
    pub delta_kva: f64,
    pub delta_total_xva: f64,
}

impl CgXvaIncrementalValuation {
    fn from_pair(base: CgXvaEnhancedValuation<f64>, combined: CgXvaEnhancedValuation<f64>) -> Self {
        Self {
            delta_t0_mtm: combined.t0_mtm - base.t0_mtm,
            delta_cva: combined.cva - base.cva,
            delta_dva: combined.dva - base.dva,
            delta_fca: combined.fca - base.fca,
            delta_fba: combined.fba - base.fba,
            delta_colva: combined.colva - base.colva,
            delta_mva: combined.mva - base.mva,
            delta_kva: combined.kva - base.kva,
            delta_total_xva: combined.total_xva - base.total_xva,
            base,
            combined,
        }
    }
}

/// Cached pre-deal incremental $\Delta\mathrm{XVA}$ report with exact 8-lane SIMD AAD gradients and pullbacks.
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaIncrementalSimdAadReport {
    pub incremental: CgXvaIncrementalValuation,
    pub delta_cva_gradients: CgXvaEnhancedGradientBundle,
    pub delta_total_xva_gradients: CgXvaEnhancedGradientBundle,
    pub delta_t0_mtm_gradients: CgXvaEnhancedGradientBundle,
    pub par_quote_sensitivities: Option<CgXvaParQuoteSensitivities>,
    pub par_swaption_vegas: Option<CgXvaParSwaptionVegaReport>,
    pub diagnostics: CgXvaSimdAadDiagnostics,
    pub deal_trade_count: usize,
    pub base_trade_count: usize,
}

impl_pullback_methods!(
    pub CgXvaEnhancedSimdAadReport,
    cva_gradients,
    total_xva_gradients,
    t0_mtm_gradients,
    ext
);
impl_pullback_methods!(
    pub CgXvaIncrementalSimdAadReport,
    delta_cva_gradients,
    delta_total_xva_gradients,
    delta_t0_mtm_gradients,
    ext
);

impl CgXvaEngine {
    pub fn try_evaluate_cg_xva_enhanced<T: Real>(
        &self,
        m: &CgXvaMarketInputs<T>,
        ext: &CgXvaMarketExtensions<T>,
        opt: &CgXvaEnhancedOptions<T>,
        trades: &[CgXvaTradeSpec],
        times: &[f64],
    ) -> Result<CgXvaEnhancedValuation<T>, CamAmcCubeError> {
        try_evaluate_cg_xva_enhanced(&self.config, m, ext, opt, trades, times)
    }
    pub fn try_compute_cg_xva_enhanced_simd_aad_greeks(
        &self,
        m: &CgXvaMarketInputs<f64>,
        ext: &CgXvaMarketExtensions<f64>,
        opt: &CgXvaEnhancedOptions<f64>,
        trades: &[CgXvaTradeSpec],
        times: &[f64],
        pb: Option<CgXvaParPullback<'_>>,
    ) -> Result<CgXvaEnhancedSimdAadReport, CamAmcCubeError> {
        try_compute_cg_xva_enhanced_simd_aad_greeks(&self.config, m, ext, opt, trades, times, pb)
    }
    pub fn try_build_base_netting_cache(
        &self,
        m: &CgXvaMarketInputs<f64>,
        ext: &CgXvaMarketExtensions<f64>,
        opt: &CgXvaEnhancedOptions<f64>,
        base: &[CgXvaTradeSpec],
        times: &[f64],
    ) -> Result<CgXvaBaseNettingCache, CamAmcCubeError> {
        CgXvaBaseNettingCache::try_build(&self.config, m, ext, opt, base, times)
    }
}

// Core Math Helpers & Pathwise Trade Evaluation

/// Domestic-numeraire convexity integral $V_k^{\mathrm{dom}}(0, t_m)$ calibrating
/// $\mathbb{E}^{N_0}[S_k(t_m,\omega)/N_0(t_m,\omega)] = P_0(0,t_m)P_k^{\mathrm{surv}}(0,t_m)$.
pub(crate) fn compute_cr_v_dom<T: Real>(cam: &CrossAssetModel<T>, cr_idx: usize, t_m: f64) -> T {
    if t_m <= 1e-15 {
        return T::zero();
    }
    let comp = &cam.cr[cr_idx];
    let rho = cam.corr[cam.ir_factor_idx(0)][cam.cr_factor_idx(cr_idx)];
    let (h_cr, h0, knots) = (comp.h(t_m), cam.ir[0].h(t_m), collect_cam_knots(cam));
    let r = 2.0_f64
        .max(max_ir_rate_scale(&cam.ir[0]))
        .max(max_ir_rate_scale(comp.lgm()));
    integrate_gl16_piecewise(0.0, t_m, &knots, r, |u| {
        let l = (h_cr - comp.h(u)) * comp.alpha(u);
        T::from_f64(0.5) * l * l + rho * h0 * cam.ir[0].alpha(u) * l
    })
}

#[inline]
pub(crate) fn eval_csa_target<T: Real>(v: T, csa: &CgXvaCsaSpec<T>) -> T {
    let x = v + csa.independent_amount;
    if x.val() > csa.threshold_call.val() {
        x - csa.threshold_call
    } else if x.val() < -csa.threshold_post.val() {
        x + csa.threshold_post
    } else {
        T::zero()
    }
}

#[inline]
pub(crate) fn csa_partials<T: Real>(v: f64, csa: &CgXvaCsaSpec<T>) -> (f64, f64, f64, f64) {
    let x = v + csa.independent_amount.val();
    if x > csa.threshold_call.val() {
        (1.0, -1.0, 0.0, 1.0)
    } else if x < -csa.threshold_post.val() {
        (1.0, 0.0, 1.0, 1.0)
    } else {
        (0.0, 0.0, 0.0, 0.0)
    }
}

// Compute each side's fixed smoothing width once. Keep the ordinary
// expression where representable and use a ratio at extreme scales.
#[derive(Clone, Copy)]
struct MtaSide<T> {
    mta: T,
    width: T,
    dwidth_dm: f64,
    width_curvature: f64,
}

impl<T: Real> MtaSide<T> {
    fn new(mta: T, eps: f64) -> Self {
        let km = 4.0 * mta.val();
        let (width, ratio) = if eps == 0.0 || km == 0.0 {
            (T::zero(), 0.0)
        } else if (km * eps).is_normal() && (km * km + eps * eps).is_normal() {
            let k = mta * 4.0;
            let r = (k * k + eps * eps).sqrt();
            (k * eps / r, eps / r.val())
        } else if km <= eps {
            let k = mta * 4.0;
            let t = k / eps;
            let r = (T::one() + t * t).sqrt();
            (k / r, 1.0 / r.val())
        } else {
            let t = T::from_f64(eps) / mta * 0.25;
            let r = (T::one() + t * t).sqrt();
            (T::from_f64(eps) / r, t.val() / r.val())
        };
        Self {
            mta,
            width,
            dwidth_dm: 4.0 * ratio * ratio * ratio,
            width_curvature: -48.0 * (1.0 - ratio * ratio) * ratio.powi(4),
        }
    }
}

pub(crate) struct MtaRules<T> {
    call: MtaSide<T>,
    post: MtaSide<T>,
}

#[derive(Clone, Copy)]
pub(crate) struct MtaTransfer<T> {
    pub(crate) gate: T,
    ramp: Option<(T, MtaSide<T>)>,
}

impl<T: Real> MtaRules<T> {
    pub(crate) fn new(csa: &CgXvaCsaSpec<T>) -> Self {
        Self {
            call: MtaSide::new(csa.mta_call, csa.mta_smooth_eps),
            post: MtaSide::new(csa.mta_post, csa.mta_smooth_eps),
        }
    }

    pub(crate) fn transfer(&self, delta: T) -> MtaTransfer<T> {
        let (side, amount) = if delta.val() >= 0.0 {
            (self.call, delta)
        } else {
            (self.post, -delta)
        };
        let constant = |gate| MtaTransfer { gate, ramp: None };
        if side.width.val() == 0.0 {
            return constant(if amount.val() >= side.mta.val() {
                T::one()
            } else {
                T::zero()
            });
        }
        let excess = amount - side.mta;
        if excess.val() <= 0.0 {
            return constant(T::zero());
        }
        if excess.val() >= side.width.val() {
            return constant(T::one());
        }
        let u = excess / side.width;
        let u2 = u * u;
        let gate = u2 * u * (T::from_f64(10.0) - T::from_f64(15.0) * u + T::from_f64(6.0) * u2);
        MtaTransfer {
            gate,
            ramp: Some((u, side)),
        }
    }
}

impl<T: Real> MtaTransfer<T> {
    // First partials of delta * gate, with the delta slope kept active
    // for the dynamic CVA sensitivity labels.
    pub(crate) fn partials(self, delta: T) -> (T, f64) {
        let Some((u, side)) = self.ramp else {
            return (self.gate, 0.0);
        };
        let om = T::one() - u;
        let dg = T::from_f64(30.0) * (u * u) * om * om;
        let signed = (delta / side.width) * dg;
        let slope = if delta.val() >= 0.0 {
            self.gate + signed
        } else {
            self.gate - signed
        };
        (slope, -signed.val() * (1.0 + u.val() * side.dwidth_dm))
    }

    pub(crate) fn amount(self, delta: T, z: T) -> T {
        // For a tiny or huge width the Hessian of the dimensionless
        // gate can overflow or vanish before multiplication by the cash.
        if T::needs_second_order()
            && let Some((u, side)) = self.ramp
        {
            let w = side.width.val();
            if !(w * w).is_normal() || !(1.0 / (w * w)).is_normal() {
                let (u, sign, dw) = (u.val(), delta.val().signum(), side.dwidth_dm);
                let b = 1.0 + u * dw;
                let dg = 30.0 * u * u * (1.0 - u) * (1.0 - u);
                let d2g = 60.0 * u * (1.0 - u) * (1.0 - 2.0 * u);
                let inv = ScaledJetCoeff::from_f64(1.0) / w;
                let gd = inv * (dg * sign);
                let gm = inv * (-dg * b);
                let zww = inv * inv * z.val();
                let dm = zww * (-sign * (d2g * b + dg * dw));
                let mm = zww * (d2g * b * b + dg * (2.0 * b * dw - u * side.width_curvature));
                return T::lift_jet2(
                    &[z, delta, side.mta],
                    z.val() * self.gate.val(),
                    &Jet2Term {
                        grad: [
                            ScaledJetCoeff::from_f64(self.gate.val()),
                            gd * z.val(),
                            gm * z.val(),
                        ],
                        hess: [
                            [ScaledJetCoeff::ZERO, gd, gm],
                            [gd, zww * d2g, dm],
                            [gm, dm, mm],
                        ],
                    },
                );
            }
        }
        self.gate * z
    }

    pub(crate) fn full(self) -> bool {
        self.gate.val() == 1.0 && !self.gate.has_nonzero_derivative_lanes()
    }
}

impl MtaTransfer<f64> {
    pub(crate) fn slope_partials(self, delta: f64) -> (f64, f64) {
        let Some((u, side)) = self.ramp else {
            return (0.0, 0.0);
        };
        let om = 1.0 - u;
        let dg = 30.0 * u * u * om * om;
        let d2g = 60.0 * u * om * (1.0 - 2.0 * u);
        let a = delta.abs() / side.width;
        let dw = side.dwidth_dm;
        (
            delta.signum() * (2.0 * dg + a * d2g) / side.width,
            -((dg + a * d2g) * (1.0 + u * dw) + a * dg * dw) / side.width,
        )
    }
}

pub(crate) fn build_csa_balances<T: Real>(
    csa: &CgXvaCsaSpec<T>,
    t0: T,
    marks: &[T],
    np: usize,
    balances: &mut [T],
    mut visit: impl FnMut(usize, T, T, MtaTransfer<T>, T),
) {
    let c0 = eval_csa_target(t0, csa);
    let rules = MtaRules::new(csa);
    for p in 0..np {
        let mut cp = c0;
        for m in 0..marks.len() / np {
            let idx = m * np + p;
            let vl = if m >= csa.mpor_steps {
                marks[(m - csa.mpor_steps) * np + p]
            } else {
                t0
            };
            let target = eval_csa_target(vl, csa);
            let d = target - cp;
            let step = rules.transfer(d);
            cp = if step.full() {
                target
            } else {
                cp + step.amount(d, d)
            };
            balances[idx] = cp;
            visit(idx, vl, d, step, cp);
        }
    }
}

fn addon_from_trade_with_fx<T: Real>(
    trade: &CgXvaTradeSpec,
    mkt: &CgXvaMarketInputs<T>,
    ext: Option<&CgXvaMarketExtensions<T>>,
) -> (CgXvaKvaTradeAddonSpec, Option<usize>) {
    let fx = |c: usize| {
        if c == 0 {
            1.0
        } else {
            mkt.fx_spots.get(c - 1).map_or(1.0, |s| s.val().abs())
        }
    };
    let last = |ts: &[f64]| ts.last().copied().unwrap_or(0.0);
    let mn = |d: f64, f: f64, c: usize| {
        let fv = f.abs() * fx(c);
        if c > 0 && fv > d.abs() {
            (fv, Some(c - 1))
        } else {
            (d.abs(), None)
        }
    };
    let cf = |c: usize| c.checked_sub(1);
    let mk = |m, (n, fi), sf, sd| {
        (
            CgXvaKvaTradeAddonSpec {
                maturity: m,
                effective_notional: n,
                supervisory_factor: sf,
                use_supervisory_duration: sd,
            },
            fi,
        )
    };
    let one = |n: f64, c: usize| (n.abs() * fx(c), cf(c));
    use CgXvaTradeSpec as Tr;
    match trade {
        Tr::VanillaSwap(s) => mk(
            last(&s.payment_times),
            one(s.notional, s.ccy_idx),
            0.005,
            true,
        ),
        Tr::FxForward(f) => mk(
            f.maturity,
            mn(f.domestic_notional, f.foreign_notional, f.foreign_ccy_idx),
            0.04,
            false,
        ),
        Tr::ConstNotionalXccy(x) => mk(
            last(&x.payment_times),
            mn(x.domestic_notional, x.foreign_notional, x.foreign_ccy_idx),
            0.04,
            false,
        ),
        Tr::BermudanSwaption(b) => mk(
            last(&b.payment_times),
            one(b.notional, b.ccy_idx),
            0.005,
            true,
        ),
        Tr::FxOption(o) => mk(
            o.expiry,
            one(o.foreign_notional, o.foreign_ccy_idx),
            0.04,
            false,
        ),
        Tr::MtmResetXccy(x) => mk(
            last(&x.payment_times),
            one(x.foreign_notional, x.foreign_ccy_idx),
            0.04,
            false,
        ),
        Tr::Zciis(z) => {
            let inf_ccy = ext
                .and_then(|e| e.inflation_factors.get(z.inf_idx))
                .map_or(0, |f| f.ccy_idx);
            mk(z.maturity, one(z.notional, inf_ccy), 0.005, true)
        }
        Tr::Cds(c) => mk(
            last(&c.payment_times),
            one(c.notional, c.ccy_idx),
            0.01,
            true,
        ),
    }
}

#[inline]
fn eval_saccr_ead<T: Real>(exp: T, a_m: T, alpha: f64) -> (T, T, T, T) {
    let (rc, d_rc) = if exp.val() > 0.0 {
        (exp, T::one())
    } else {
        (T::zero(), T::zero())
    };
    let (pfe, dpe, dpa) = crate::saccr::static_pfe(exp, a_m);
    let al = T::from_f64(alpha);
    (al * (rc + pfe), al * (d_rc + dpe), dpe, dpa)
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_unpaid_cf<T: Real>(
    inc: bool,
    lag: usize,
    m: usize,
    p: usize,
    np: usize,
    n0_m: T,
    cf: &[T],
    cfd: &[T],
    n0: &[T],
    off: usize,
) -> T {
    if !inc {
        return T::zero();
    }
    if lag == 0 {
        return cfd[off + m * np + p];
    }
    let mut acc = T::zero();
    for j in (m + 1).saturating_sub(lag)..=m {
        let cj = cf[off + j * np + p];
        acc += if j == m {
            cj
        } else {
            cj * (n0_m / n0[j * np + p])
        };
    }
    acc
}

pub(crate) fn build_addon_schedule_from_specs<T: Real>(
    trade_addons: &[CgXvaKvaTradeAddonSpec],
    trades: &[CgXvaTradeSpec],
    mkt: &CgXvaMarketInputs<T>,
    ext: &CgXvaMarketExtensions<T>,
    times: &[f64],
    margined: bool,
    mpor: f64,
) -> (Vec<T>, Vec<T>, Vec<f64>) {
    let (nt, n_fx) = (times.len(), mkt.fx_spots.len());
    let pairs: Vec<(CgXvaKvaTradeAddonSpec, Option<usize>)> = if trade_addons.is_empty() {
        map_v(trades, |t| addon_from_trade_with_fx(t, mkt, Some(ext)))
    } else {
        map_v(trade_addons, |a| (a.clone(), None))
    };
    let mut per_tr = vec![T::zero(); pairs.len() * nt];
    let mut agg = vec![T::zero(); nt];
    let mut dfx = vec![0.0; nt * n_fx];
    for (i, (a, fx_i)) in pairs.iter().enumerate() {
        for (m, &t) in times.iter().enumerate() {
            let v = a.addon_at(t, margined, mpor);
            let vt = if let Some(f) = *fx_i
                && let Some(&sp) = mkt.fx_spots.get(f)
                && sp.val().abs() > 0.0
            {
                let sc = v / sp.val().abs();
                dfx[m * n_fx + f] += sc * sp.val().signum();
                T::from_f64(sc) * if sp.val() >= 0.0 { sp } else { -sp }
            } else {
                T::from_f64(v)
            };
            per_tr[i * nt + m] = vt;
            agg[m] += vt;
        }
    }
    (per_tr, agg, dfx)
}

fn build_addon_schedule<T: Real>(
    kva: Option<&CgXvaKvaSpec<T>>,
    trades: &[CgXvaTradeSpec],
    mkt: &CgXvaMarketInputs<T>,
    ext: &CgXvaMarketExtensions<T>,
    times: &[f64],
    margined: bool,
    mpor: f64,
) -> (Vec<T>, Vec<T>, Vec<f64>) {
    let (nt, n_fx) = (times.len(), mkt.fx_spots.len());
    let Some(spec) = kva else {
        return (Vec::new(), vec![T::zero(); nt], vec![0.0; nt * n_fx]);
    };
    build_addon_schedule_from_specs(&spec.trade_addons, trades, mkt, ext, times, margined, mpor)
}

pub(crate) struct DefaultIncrements<T> {
    pathwise: bool,
    values: Vec<T>,
}

impl<T: Copy> DefaultIncrements<T> {
    #[inline]
    pub(crate) fn at(&self, date: usize, idx: usize) -> T {
        self.values[if self.pathwise { idx } else { date }]
    }
}

pub(crate) struct ExposurePathState<T: Real> {
    pub(crate) n0: Vec<T>,
    pub(crate) sc: Vec<T>,
    pub(crate) sb: Vec<T>,
    pub(crate) dc: DefaultIncrements<T>,
    pub(crate) db: DefaultIncrements<T>,
    pub(crate) exp_states: Vec<T>,
}

struct PathEvalCtx<'a, T: Real> {
    cam: &'a CrossAssetModel<T>,
    curves: &'a [ZeroCurve<T>],
    precomp: &'a TradeEvalPrecomp<T>,
    market_f64: &'a CgXvaMarketInputs<f64>,
    ext_f64: &'a CgXvaMarketExtensions<f64>,
    grid: &'a CgSimulationGrid<T>,
    times: &'a [f64],
    np: usize,
    states: &'a [T],
    nums: &'a [T],
}

// A small trade may only become visible when a later deal offsets the
// rest of the set. Carry the low part across the cache boundary.
fn net_parts<T: Real>(sum: OrderedSum<T>) -> (T, f64) {
    let value = sum.value();
    let (main, error) = sum.split_value();
    // If an intermediate carried beyond f64 range cannot be unscaled,
    // the rounded aggregate is still authoritative.
    let low = (main.val() - value.val()) + error.val();
    (value, if low.is_finite() { low } else { 0. })
}

// Retain the usual grouped sum except when opposing marks nearly cancel.
fn combine_marks(a: f64, b: f64, a_low: f64, b_low: f64) -> f64 {
    let total = a + b;
    if (a_low == 0. && b_low == 0.) || total.abs() > f64::EPSILON.sqrt() * a.abs().max(b.abs()) {
        total
    } else {
        crate::simm::exact_dot([a, b, a_low, b_low].map(|x| (x, 1.)))
    }
}

struct PathTradeEval<T: Real> {
    t0_mtm: T,
    t0_low: f64,
    path_low: Vec<f64>,
    t0_per_trade: Vec<T>,
    v_all: Vec<T>,
    cf_all: Vec<T>,
    cf_date_all: Vec<T>,
    v_tr: Vec<T>,
    cf_tr: Vec<T>,
    cf_date_tr: Vec<T>,
    berm_policies: Vec<FittedBermudanPolicy>,
}

impl<T: Real> PathEvalCtx<'_, T> {
    fn cf_at(
        &self,
        ti: usize,
        tr: &CgXvaTradeSpec,
        window: CashflowWindow,
        p: usize,
        n0_m: T,
    ) -> T {
        let d = self.cam.state_dim();
        eval_trade_cashflows_in_interval_ext(
            self.cam,
            self.curves,
            tr,
            &self.precomp.entries[ti],
            window,
            &self.grid.times,
            &self.states[p * d..],
            self.np * d,
            &self.nums[p..],
            self.np,
            n0_m,
        )
    }
}

fn eval_trades_on_paths<T: Real>(
    ctx: &PathEvalCtx<'_, T>,
    trades: &[CgXvaTradeSpec],
    frozen_berm: Option<&[FittedBermudanPolicy]>,
    need_cfd: bool,
    need_tr: bool,
    keep_parts: bool,
) -> Result<PathTradeEval<T>, CamAmcCubeError> {
    let (nt, n_tr, np, dim) = (ctx.times.len(), trades.len(), ctx.np, ctx.cam.state_dim());
    let (sg, ts, e2s, sts, nms, x0) = (
        &ctx.grid.times,
        ctx.times,
        &ctx.grid.exp_to_sim,
        ctx.states,
        ctx.nums,
        ctx.cam.initial_state(),
    );
    let mut t0_per_trade: Vec<T> = trades
        .iter()
        .enumerate()
        .map(|(i, tr)| {
            eval_trade_at_ext(
                ctx.cam,
                ctx.curves,
                tr,
                &ctx.precomp.entries[i],
                0,
                0.0,
                &x0,
                |k, _| Some(x0[k]),
            )
        })
        .collect();
    let pairs = crate::cg_xva_sensi::OffsetPairs::new(trades);
    let mut t0 = OrderedSum::default();
    for (i, &v) in t0_per_trade.iter().enumerate() {
        t0.add(pairs.net(i, v));
    }
    let columns = 2 + usize::from(need_cfd);
    let mut path_low = if keep_parts && n_tr > 1 {
        path_buffer(nt, np, columns, 0_f64)?
    } else {
        Vec::new()
    };
    let [mut v_all, mut cf_all] = [
        path_buffer(nt, np, 1, T::zero())?,
        path_buffer(nt, np, 1, T::zero())?,
    ];
    let mut cf_date_all = z_buf(nt * np, need_cfd);
    let [mut v_tr, mut cf_tr] = [0; 2].map(|_| z_buf(n_tr * nt * np, need_tr));
    let mut cf_date_tr = z_buf(n_tr * nt * np, need_tr && need_cfd);
    let mut berm_policies = Vec::new();
    if trades
        .iter()
        .any(|t| matches!(t, CgXvaTradeSpec::BermudanSwaption(_)))
    {
        berm_policies = if let Some(fb) = frozen_berm {
            fb.to_vec()
        } else {
            let (cf, _, camf) = build_curves_and_cam_ext(ctx.market_f64, ctx.ext_f64)?;
            let (sf, nf) = (vals(sts), vals(nms));
            let mut out = Vec::new();
            for (ti, tr) in trades.iter().enumerate() {
                if let CgXvaTradeSpec::BermudanSwaption(b) = tr {
                    out.push(
                        fit_single_bermudan_policy(ti, b, &camf, &cf, sg, ts, e2s, np, &sf, &nf)?.0,
                    );
                }
            }
            out
        };
        for pol in &berm_policies {
            let (bt0, bm, bcf) = eval_frozen_policy_on_states(
                std::slice::from_ref(pol),
                ctx.cam,
                ctx.curves,
                sg,
                ts,
                e2s,
                np,
                sts,
                nms,
            )?;
            t0_per_trade[pol.trade_idx] = bt0;
            t0.add(bt0);
            let off = pol.trade_idx * nt * np;
            for i in 0..(nt * np) {
                v_all[i] += bm[i];
                cf_all[i] += bcf[i];
                if need_tr {
                    v_tr[off + i] += bm[i];
                    cf_tr[off + i] += bcf[i];
                }
            }
            if need_cfd {
                let mut b_prev_t = 0.0_f64;
                for (m, (&t_m, &sk)) in ts.iter().zip(e2s).enumerate() {
                    let window = CashflowWindow::new(b_prev_t, t_m).on_date();
                    b_prev_t = t_m;
                    if window.is_empty() {
                        continue;
                    }
                    for p in 0..np {
                        let Some(j) = pol.tau_star[p].filter(|&j| pol.ex_sim_indices[j] <= sk)
                        else {
                            continue;
                        };
                        let cfd = match pol.settlement {
                            BermudanSettlement::Physical => {
                                eval_vanilla_swap_cashflows_in_interval(
                                    ctx.cam,
                                    ctx.curves,
                                    &pol.ex_swaps[j],
                                    window.after(pol.ex_times[j]),
                                    sg,
                                    &sts[p * dim..],
                                    np * dim,
                                    &nms[p..],
                                    np,
                                    nms[sk * np + p],
                                )
                            }
                            BermudanSettlement::CashSettled => {
                                if window.contains(pol.ex_times[j]) {
                                    bcf[m * np + p]
                                } else {
                                    T::zero()
                                }
                            }
                        };
                        cf_date_all[m * np + p] += cfd;
                        if need_tr {
                            cf_date_tr[off + m * np + p] += cfd;
                        }
                    }
                }
            }
        }
    }
    let mut prev_t = 0.0_f64;
    for (m, (&t_m, &sk)) in ts.iter().zip(e2s).enumerate() {
        let dt = t_m - prev_t;
        let window = CashflowWindow::new(prev_t, t_m);
        for p in 0..np {
            let (n0_m, st) = (nms[sk * np + p], &sts[(sk * np + p) * dim..][..dim]);
            let st_at = |i, t| nearest_time_index(sg, t).map(|rk| sts[(rk * np + p) * dim + i]);
            let idx = m * np + p;
            let [mut v, mut cf, mut date] = [OrderedSum::default(); 3];
            if !berm_policies.is_empty() {
                v.add(v_all[idx]);
                cf.add(cf_all[idx]);
                if need_cfd {
                    date.add(cf_date_all[idx]);
                }
            }
            for (ti, tr) in trades.iter().enumerate() {
                if matches!(tr, CgXvaTradeSpec::BermudanSwaption(_)) {
                    continue;
                }
                let vt = eval_trade_at_ext(
                    ctx.cam,
                    ctx.curves,
                    tr,
                    &ctx.precomp.entries[ti],
                    m + 1,
                    t_m,
                    st,
                    st_at,
                );
                let cft = if dt > 0.0 {
                    ctx.cf_at(ti, tr, window, p, n0_m)
                } else {
                    T::zero()
                };
                let cfd = if need_cfd {
                    ctx.cf_at(ti, tr, window.on_date(), p, n0_m)
                } else {
                    T::zero()
                };
                v.add(pairs.net(ti, vt));
                cf.add(pairs.net(ti, cft));
                if need_cfd {
                    date.add(pairs.net(ti, cfd));
                }
                if need_tr {
                    let ti_idx = (ti * nt + m) * np + p;
                    (v_tr[ti_idx], cf_tr[ti_idx]) = (vt, cft);
                    if need_cfd {
                        cf_date_tr[ti_idx] = cfd;
                    }
                }
            }
            if !path_low.is_empty() {
                let low = &mut path_low[idx * columns..][..columns];
                (v_all[idx], low[0]) = net_parts(v);
                (cf_all[idx], low[1]) = net_parts(cf);
                if need_cfd {
                    (cf_date_all[idx], low[2]) = net_parts(date);
                }
            } else {
                v_all[idx] = v.value();
                cf_all[idx] = cf.value();
                if need_cfd {
                    cf_date_all[idx] = date.value();
                }
            }
        }
        prev_t = t_m;
    }
    let (t0_mtm, t0_low) = if keep_parts {
        net_parts(t0)
    } else {
        (t0.value(), 0.)
    };
    Ok(PathTradeEval {
        t0_mtm,
        t0_low,
        path_low,
        t0_per_trade,
        v_all,
        cf_all,
        cf_date_all,
        v_tr,
        cf_tr,
        cf_date_tr,
        berm_policies,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_exposure_state<T: Real>(
    cam: &CrossAssetModel<T>,
    mkt: &CgXvaMarketInputs<T>,
    wwr: CgXvaWwrSpec,
    times: &[f64],
    e2s: &[usize],
    np: usize,
    states: &[T],
    nums: &[T],
    need_exp_st: bool,
) -> Result<ExposurePathState<T>, crate::cube::CubeError> {
    let (nt, dim) = (times.len(), cam.state_dim());
    let mut n0 = path_buffer(nt, np, 1, T::one())?;
    let mut exp_states = if need_exp_st {
        path_buffer(nt, np, dim, T::zero())?
    } else {
        Vec::new()
    };
    for (m, &sk) in e2s.iter().enumerate() {
        n0[m * np..(m + 1) * np].copy_from_slice(&nums[sk * np..(sk + 1) * np]);
        if need_exp_st {
            exp_states[m * np * dim..(m + 1) * np * dim]
                .copy_from_slice(&states[sk * np * dim..(sk + 1) * np * dim]);
        }
    }

    let credit =
        |curve: &CgXvaHazardCurveSpec<T>, cr: Option<usize>| -> Result<_, crate::cube::CubeError> {
            let pathwise = cr.is_some();
            let mut surv = path_buffer(nt, np, 1, T::one())?;
            let mut values = path_buffer(nt, if pathwise { np } else { 1 }, 1, T::zero())?;
            let mut shifts = z_buf(np, pathwise);
            let mut prev_t = 0.;
            for (m, (&t, &sk)) in times.iter().zip(e2s).enumerate() {
                let base = curve.survival_probability(t);
                let integrated = curve.integrated_hazard(prev_t, t);
                let offset = m * np;
                if let Some(k) = cr {
                    let (zi, yi) = cam.cr_state_indices(k);
                    let h = cam.cr[k].h(t);
                    let v = compute_cr_v_dom(cam, k, t);
                    for (p, prev_shift) in shifts.iter_mut().enumerate() {
                        let st = &states[(sk * np + p) * dim..][..dim];
                        let shift = -h * st[zi] + st[yi] - v;
                        let idx = offset + p;
                        let prev = if m == 0 { T::one() } else { surv[idx - np] };
                        let curr = base * shift.exp();
                        surv[idx] = curr;
                        values[idx] = signed_default_mass(
                            prev,
                            curr,
                            (*prev_shift - shift) + integrated,
                            T::exp_m1,
                            T::select_ge_zero,
                        );
                        *prev_shift = shift;
                    }
                } else {
                    // All paths share a deterministic marginal.
                    let prev = if m == 0 { T::one() } else { surv[offset - np] };
                    surv[offset..offset + np].fill(base);
                    values[m] = crate::metrics::default_mass(prev, integrated);
                }
                prev_t = t;
            }
            Ok((surv, DefaultIncrements { pathwise, values }))
        };
    let (sc, dc) = credit(&mkt.cpty_hazard, wwr.cpty_cr_idx)?;
    let (sb, db) = credit(&mkt.own_hazard, wwr.own_cr_idx)?;
    Ok(ExposurePathState {
        n0,
        sc,
        sb,
        dc,
        db,
        exp_states,
    })
}

// Unified Primal Simulation, Aggregation & Single-Pass Euler Allocator

struct EulerTradeInputs<'a, T: Real> {
    t0_tr: &'a [T],
    v_tr: &'a [T],
    cf_tr: &'a [T],
    cf_date_tr: &'a [T],
    addon_tr: &'a [T],
}
struct EulerStepWeights<T: Real> {
    w_cva: T,
    w_dva: T,
    w_fca: T,
    w_fba: T,
    w_col: T,
    w_kva: T,
    kva_rwa_alpha: T,
    d_pfe_de: T,
    d_pfe_da: T,
}
pub(crate) struct EulerAccum<T: Real> {
    epe: Vec<Vec<T>>,
    ene: Vec<Vec<T>>,
    pub(crate) current: Vec<[ExposureSum<T>; 2]>,
    pub(crate) comp: Vec<[ExposureSum<T>; 7]>,
    pub(crate) dv_buf: Vec<Vec<T>>,
}

impl<T: Real> EulerAccum<T> {
    pub(crate) fn new(n_tr: usize, nt: usize, np: usize) -> Self {
        Self {
            epe: vec![vec![T::zero(); nt]; n_tr],
            ene: vec![vec![T::zero(); nt]; n_tr],
            current: vec![[ExposureSum::new(); 2]; n_tr],
            comp: vec![[ExposureSum::new(); 7]; n_tr],
            dv_buf: vec![vec![T::zero(); np]; n_tr],
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn push_path(
        &mut self,
        m: usize,
        p: usize,
        dt_pos: bool,
        v_ns: T,
        c_val: T,
        exp: T,
        n0: T,
        inp: &AggInputs<'_, T>,
        tr: &EulerTradeInputs<'_, T>,
        w: &EulerStepWeights<T>,
    ) {
        let (nt, np) = (inp.times.len(), inp.config.n_paths);
        let (has_csa, has_kva) = (inp.options.csa.is_some(), inp.options.kva.is_some());
        let lag = inp.options.csa.as_ref().map_or(0, |c| c.mpor_steps);
        let inc_cf = inp
            .options
            .csa
            .as_ref()
            .is_some_and(|c| c.include_mpor_cashflow_gap);
        let inv_n = T::from_f64(1.0 / tr.t0_tr.len() as f64);
        let v_lag = if !has_csa {
            v_ns
        } else if m >= lag {
            inp.v_all[(m - lag) * np + p]
        } else {
            inp.v_t0
        };
        let use_lag = has_csa && v_lag.val().abs() > EULER_ZERO_TOL;
        let use_curr = !use_lag && v_ns.val().abs() > EULER_ZERO_TOL;
        let c_zero = c_val.val() == 0.0 && !c_val.has_nonzero_derivative_lanes();
        for (ti, &t0_i) in tr.t0_tr.iter().enumerate() {
            let off = ti * nt * np;
            let (vi, cfi) = (tr.v_tr[off + m * np + p], tr.cf_tr[off + m * np + p]);
            self.dv_buf[ti][p] = clean_pnl(
                vi,
                cfi,
                if m == 0 {
                    t0_i
                } else {
                    tr.v_tr[off + (m - 1) * np + p]
                },
            );
            let ci = if c_zero {
                T::zero()
            } else if use_lag {
                c_val
                    * (if m >= lag {
                        tr.v_tr[off + (m - lag) * np + p]
                    } else {
                        t0_i
                    } / v_lag)
            } else if use_curr {
                c_val * (vi / v_ns)
            } else {
                c_val * inv_n
            };
            let cfui = if dt_pos || lag == 0 {
                eval_unpaid_cf(
                    inc_cf,
                    lag,
                    m,
                    p,
                    np,
                    n0,
                    tr.cf_tr,
                    tr.cf_date_tr,
                    &inp.es.n0,
                    off,
                )
            } else {
                T::zero()
            };
            let ei = closeout_exposure(vi, ci, cfui);
            let c = &mut self.comp[ti];
            if exp.val() > 0.0 {
                self.current[ti][0].push(ei / n0);
                if dt_pos {
                    c[0].push(w.w_cva * ei);
                    c[2].push(w.w_fca * ei);
                }
            } else if exp.val() < 0.0 {
                self.current[ti][1].push((-ei) / n0);
                if dt_pos {
                    c[1].push(w.w_dva * (-ei));
                    c[3].push(w.w_fba * (-ei));
                }
            }
            if dt_pos {
                c[4].push(w.w_col * ci);
                if has_kva {
                    let rci = if exp.val() > 0.0 { ei } else { T::zero() };
                    let pfei = w.d_pfe_de * ei + w.d_pfe_da * tr.addon_tr[ti * nt + m];
                    c[6].push(w.w_kva * w.kva_rwa_alpha * (rci + pfei));
                }
            }
        }
    }
    pub(crate) fn finish_date(&mut self, m: usize, inv_np: T) {
        for (ti, current) in self.current.iter_mut().enumerate() {
            let [pos, neg] = std::mem::replace(current, [ExposureSum::new(); 2]);
            self.epe[ti][m] = pos.per_path_with_zeros(inv_np);
            self.ene[ti][m] = neg.per_path_with_zeros(inv_np);
        }
    }

    pub(crate) fn add_gaussian_mva(&mut self, centered: &[T], inv_np: T, weight: T) {
        for (c, row) in self.comp.iter_mut().zip(&mut self.dv_buf) {
            let scale = center_dim_samples(row, inv_np);
            let cov = row
                .iter()
                .zip(centered)
                .fold(T::zero(), |a, (&x, &y)| a + x * y)
                * inv_np;
            c[5].push(weight * cov * scale);
        }
    }

    pub(crate) fn take_trade(
        &mut self,
        ti: usize,
        t0_mtm: T,
        inv_np: T,
    ) -> Option<CgXvaTradeEulerAllocation<T>> {
        let c = self.comp[ti];
        let [cva, dva, fca, fba, colva, mva, kva] = std::array::from_fn(|i| {
            // MVA projections already include their path average.
            c[i].per_path_with_zeros(if i == 5 { T::one() } else { inv_np })
        });
        let total_xva = cva - dva + fca - fba + colva + mva + kva;
        if !total_xva.all_lanes_finite()
            || !t0_mtm.all_lanes_finite()
            || self.epe[ti]
                .iter()
                .chain(&self.ene[ti])
                .any(|x| !x.all_lanes_finite())
        {
            return None;
        }
        Some(CgXvaTradeEulerAllocation {
            trade_index: ti,
            t0_mtm,
            allocated_epe: std::mem::take(&mut self.epe[ti]),
            allocated_ene: std::mem::take(&mut self.ene[ti]),
            cva,
            dva,
            fca,
            fba,
            colva,
            mva,
            kva,
            total_xva,
        })
    }

    fn finish(
        mut self,
        t0_tr: &[T],
        inv_np: T,
    ) -> Result<Vec<CgXvaTradeEulerAllocation<T>>, CamAmcCubeError> {
        t0_tr
            .iter()
            .enumerate()
            .map(|(i, &t0)| {
                self.take_trade(i, t0, inv_np)
                    .ok_or_else(|| nf_err(format!("non-finite Euler trade {i}")))
            })
            .collect()
    }
}

macro_rules! impl_metric_cot {
    (vecs: [$($v:ident),+]; nt_vecs: [$($n:ident),+]; scalars: [$($s:ident),+]) => {
        #[derive(Clone, Debug)]
        struct MetricCotangents {
            $($v: Vec<f64>,)+
            $($n: Vec<f64>,)+
            $($s: f64,)+
            d_fx_addon: Vec<f64>,
            gamma_state: Vec<f64>,
            csa: CgXvaCsaGradients,
            kva: CgXvaKvaGradients,
        }
        impl MetricCotangents {
            fn zeros(nt: usize, np: usize, dim: usize, n_fx: usize, cond: bool) -> Self {
                let len = nt * np;
                Self {
                    $($v: vec![0.0; len],)+
                    $($n: vec![0.0; nt],)+
                    $($s: 0.0,)+
                    d_fx_addon: vec![0.0; n_fx],
                    gamma_state: z_buf(len * dim, cond),
                    csa: CgXvaCsaGradients::default(),
                    kva: CgXvaKvaGradients::default(),
                }
            }
            fn sub(&self, r: &Self) -> Self {
                Self {
                    $($v: sub_v(&self.$v, &r.$v),)+
                    $($n: sub_v(&self.$n, &r.$n),)+
                    $($s: self.$s - r.$s,)+
                    d_fx_addon: sub_v(&self.d_fx_addon, &r.d_fx_addon),
                    gamma_state: sub_v(&self.gamma_state, &r.gamma_state),
                    csa: self.csa.sub(&r.csa),
                    kva: self.kva.sub(&r.kva),
                }
            }
        }
    };
}
impl_metric_cot!(
    vecs: [alpha_v, cf_cot, cf_date_cot, beta_n0, d_sc_path, d_sb_path];
    nt_vecs: [d_sc0, d_sb0, d_df0];
    scalars: [alpha_t0, d_borrow, d_lend, d_im]
);

struct Pass1CotRecorder {
    c_all: Vec<f64>,
    cot_cva: MetricCotangents,
    cot_tot: MetricCotangents,
}

struct AggInputs<'a, T: Real> {
    config: &'a CgXvaConfig,
    market: &'a CgXvaMarketInputs<T>,
    options: &'a CgXvaEnhancedOptions<T>,
    curves: &'a [ZeroCurve<T>],
    times: &'a [f64],
    exp_to_sim: &'a [usize],
    dim: usize,
    es: &'a ExposurePathState<T>,
    v_t0: T,
    v_all: &'a [T],
    cf_all: &'a [T],
    cf_date_all: &'a [T],
    addon_agg: &'a [T],
    addon_dfx: &'a [f64],
    euler: Option<EulerTradeInputs<'a, T>>,
}

struct PrimalBundle<T: Real> {
    curves: Vec<ZeroCurve<T>>,
    inf_curves: Vec<ZeroCurve<T>>,
    cam: CrossAssetModel<T>,
    grid: CgSimulationGrid<T>,
    states: Vec<T>,
    nums: Vec<T>,
    es: ExposurePathState<T>,
    eval: PathTradeEval<T>,
    addon_agg: Vec<T>,
    addon_dfx: Vec<f64>,
    valuation: CgXvaEnhancedValuation<T>,
    rec: Option<Pass1CotRecorder>,
}

enum Evaluation<'a> {
    Value,
    Compression,
    Adjoint,
    Cache(&'a [f64]),
}

fn eval_primal_bundle<T: Real>(
    config: &CgXvaConfig,
    market: &CgXvaMarketInputs<T>,
    extensions: &CgXvaMarketExtensions<T>,
    options: &CgXvaEnhancedOptions<T>,
    trades: &[CgXvaTradeSpec],
    times: &[f64],
    mode: Evaluation<'_>,
) -> Result<PrimalBundle<T>, CamAmcCubeError> {
    validate_cg_inputs_ext(config, market, extensions, trades, times)?;
    options.validate(extensions, trades.len())?;
    let extra_times = match mode {
        Evaluation::Cache(times) => times,
        _ => &[],
    };
    if extra_times.iter().any(|t| !t.is_finite() || *t < 0.0) {
        return Err(cfg_err("extra_sim_times must be finite >= 0"));
    }
    let (curves, inf_curves, cam) = build_curves_and_cam_ext(market, extensions)?;
    let precomp = TradeEvalPrecomp::build(&cam, &inf_curves, extensions, trades, times)?;
    let st = build_sim_grid(trades, times, extra_times.iter().copied());
    let grid = CgSimulationGrid::from_sim_grid(config, st, times, &cam, &curves)?;
    let (states, nums) = grid.simulate(&cam, &curves, &cam.initial_state())?;
    let (m_f64, ext_f64) = (primal_market(market), extensions.primal_extensions());
    let want_eu = (matches!(mode, Evaluation::Compression) || options.compute_euler_allocation)
        && !trades.is_empty();
    let is_cond = matches!(config.dim_mode, MvaDimMode::ConditionalRegression { .. });
    let pctx = PathEvalCtx {
        cam: &cam,
        curves: &curves,
        precomp: &precomp,
        market_f64: &m_f64,
        ext_f64: &ext_f64,
        grid: &grid,
        times,
        np: config.n_paths,
        states: &states,
        nums: &nums,
    };
    let eval = eval_trades_on_paths(
        &pctx,
        trades,
        None,
        options.need_cf_date(),
        want_eu,
        matches!(mode, Evaluation::Cache(_)),
    )?;
    let es = build_exposure_state(
        &cam,
        market,
        options.wwr,
        times,
        &grid.exp_to_sim,
        config.n_paths,
        &states,
        &nums,
        is_cond,
    )?;
    let (addon_tr, addon_agg, addon_dfx) = build_addon_schedule(
        options.kva.as_ref(),
        trades,
        market,
        extensions,
        times,
        options.csa.is_some() || market.csa_threshold.is_some(),
        config.mpor_years,
    );
    let euler = want_eu.then_some(EulerTradeInputs {
        t0_tr: &eval.t0_per_trade,
        v_tr: &eval.v_tr,
        cf_tr: &eval.cf_tr,
        cf_date_tr: &eval.cf_date_tr,
        addon_tr: &addon_tr,
    });
    let agg_in = AggInputs {
        config,
        market,
        options,
        curves: &curves,
        times,
        exp_to_sim: &grid.exp_to_sim,
        dim: cam.state_dim(),
        es: &es,
        v_t0: eval.t0_mtm,
        v_all: &eval.v_all,
        cf_all: &eval.cf_all,
        cf_date_all: &eval.cf_date_all,
        addon_agg: &addon_agg,
        addon_dfx: &addon_dfx,
        euler,
    };
    let (valuation, rec) = aggregate_enhanced(
        &agg_in,
        matches!(mode, Evaluation::Adjoint | Evaluation::Cache(_)),
    )?;
    Ok(PrimalBundle {
        curves,
        inf_curves,
        cam,
        grid,
        states,
        nums,
        es,
        eval,
        addon_agg,
        addon_dfx,
        valuation,
        rec,
    })
}

/// Evaluates enhanced CG-XVA over generic `T: Real` (`f64`, `Dual<N>`, `Dual2<N>`, `TapeVar`),
/// supporting MPoR-CSA (`ColVA`), correlated `CrLgm1f` WWR/RWR, pathwise SA-CCR `KVA`, and
/// single-pass Pykhtin–Rosen Euler trade allocation.
pub fn try_evaluate_cg_xva_enhanced<T: Real>(
    config: &CgXvaConfig,
    market: &CgXvaMarketInputs<T>,
    extensions: &CgXvaMarketExtensions<T>,
    options: &CgXvaEnhancedOptions<T>,
    trades: &[CgXvaTradeSpec],
    exposure_times: &[f64],
) -> Result<CgXvaEnhancedValuation<T>, CamAmcCubeError> {
    TapeScope::rollback_on_err(|| {
        Ok(eval_primal_bundle(
            config,
            market,
            extensions,
            options,
            trades,
            exposure_times,
            Evaluation::Value,
        )?
        .valuation)
    })
}

struct CsaTape {
    th: Vec<f64>,
    dmta: Vec<f64>,
    vlag: Vec<f64>,
    icall: Vec<bool>,
}

fn unfold_csa_cotangents<T: Real>(
    inp: &AggInputs<'_, T>,
    ctape: &CsaTape,
    bar_e: &[f64],
    bar_c: Option<&[f64]>,
    cot: &mut MetricCotangents,
) {
    let (nt, np) = (inp.times.len(), inp.config.n_paths);
    if let Some(csa) = &inp.options.csa {
        let (lag, inc_cf) = (csa.mpor_steps, csa.include_mpor_cashflow_gap);
        for p in 0..np {
            for m in 0..nt {
                let (idx, be) = (m * np + p, bar_e[m * np + p]);
                if be == 0.0 {
                    continue;
                }
                cot.alpha_v[idx] += be;
                if inc_cf && lag == 0 {
                    cot.cf_date_cot[idx] += be;
                } else if inc_cf {
                    let n0m = inp.es.n0[idx].val();
                    for j in (m + 1).saturating_sub(lag)..=m {
                        let ji = j * np + p;
                        if j == m {
                            cot.cf_cot[ji] += be;
                        } else {
                            let (n0j, cfj) = (inp.es.n0[ji].val(), inp.cf_all[ji].val());
                            let r = n0m / n0j;
                            cot.cf_cot[ji] += be * r;
                            cot.beta_n0[idx] += be * (cfj / n0j);
                            cot.beta_n0[ji] -= be * (cfj * r / n0j);
                        }
                    }
                }
            }
            let mut apply_csa = |v: f64, w: f64, dst: Option<usize>| {
                if w == 0.0 {
                    return;
                }
                let (dv, dhc, dhp, dia) = csa_partials(v, csa);
                cot.csa.d_threshold_call += w * dhc;
                cot.csa.d_threshold_post += w * dhp;
                cot.csa.d_independent_amount += w * dia;
                if let Some(i) = dst {
                    cot.alpha_v[i] += w * dv;
                } else {
                    cot.alpha_t0 += w * dv;
                }
            };
            let mut carry = 0.0;
            for m in (0..nt).rev() {
                let idx = m * np + p;
                let bc = bar_c.map_or(0.0, |v| v[idx]) - bar_e[idx] + carry;
                let (bt, dm) = (bc * ctape.th[idx], ctape.dmta[idx]);
                carry = bc * (1.0 - ctape.th[idx]);
                if dm != 0.0 {
                    if ctape.icall[idx] {
                        cot.csa.d_mta_call += bc * dm;
                    } else {
                        cot.csa.d_mta_post += bc * dm;
                    }
                }
                apply_csa(ctape.vlag[idx], bt, (m >= lag).then(|| (m - lag) * np + p));
            }
            apply_csa(inp.v_t0.val(), carry, None);
        }
    } else if let Some(h) = inp.market.csa_threshold {
        for i in 0..(nt * np) {
            if inp.v_all[i].val().abs() <= h.val() {
                cot.alpha_v[i] += bar_e[i];
            }
        }
    } else {
        for i in 0..(nt * np) {
            cot.alpha_v[i] += bar_e[i];
        }
    }
    for (is_none, dst, src) in [
        (
            inp.options.wwr.cpty_cr_idx.is_none(),
            &mut cot.d_sc0,
            &mut cot.d_sc_path,
        ),
        (
            inp.options.wwr.own_cr_idx.is_none(),
            &mut cot.d_sb0,
            &mut cot.d_sb_path,
        ),
    ] {
        if is_none {
            for m in 0..nt {
                dst[m] += src[m * np..(m + 1) * np].iter().sum::<f64>();
            }
            src.fill(0.0);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_mva_step<T: Real>(
    m: usize,
    t_m: f64,
    dt: f64,
    dv_buf: &mut [T],
    sw_buf: &[T],
    inp: &AggInputs<'_, T>,
    euler: &mut Option<EulerAccum<T>>,
    cot_tot: Option<&mut MetricCotangents>,
) -> Result<(T, T), CamAmcCubeError> {
    let (np, dt_t, es) = (inp.config.n_paths, T::from_f64(dt), inp.es);
    let (inv_f, inv_np, dsc) = (
        1.0 / np as f64,
        T::from_f64(1.0 / np as f64),
        Q_99 * (inp.config.mpor_years / dt).sqrt(),
    );
    match inp.config.dim_mode {
        MvaDimMode::UnconditionalGaussian => {
            let (sig, scale) = gaussian_dim(dv_buf, inv_np)?;
            let dim_m = T::from_f64(dsc) * (sig * scale);
            let (sc0, sb0, df0) = (
                inp.market.cpty_hazard.survival_probability(t_m),
                inp.market.own_hazard.survival_probability(t_m),
                inp.curves[0].discount_factor(t_m),
            );
            let w0 = sc0 * sb0;
            let cv_c = if inp.options.wwr.is_active() {
                (0..np).fold(T::zero(), |a, p| a + (sw_buf[p] - w0) / es.n0[m * np + p]) * inv_np
            } else {
                T::zero()
            };
            let ds = df0 * w0 + cv_c;
            let wm = inp.market.im_funding_spread * dt_t * ds;
            if let Some(eu) = euler.as_mut()
                && sig.val() > 0.0
            {
                eu.add_gaussian_mva(dv_buf, inv_np, wm * (T::from_f64(dsc) / sig));
            }
            if let Some(ct) = cot_tot {
                let (df0f, sc0f, sb0f, w0f) = (df0.val(), sc0.val(), sb0.val(), w0.val());
                let bds = inp.market.im_funding_spread.val() * dt * dim_m.val();
                ct.d_im += dt * ds.val() * dim_m.val();
                ct.d_df0[m] += bds * w0f;
                let in0_m = if inp.options.wwr.is_active() {
                    (0..np).map(|p| 1.0 / es.n0[m * np + p].val()).sum::<f64>() * inv_f
                } else {
                    0.0
                };
                ct.d_sc0[m] += bds * (df0f - in0_m) * sb0f;
                ct.d_sb0[m] += bds * (df0f - in0_m) * sc0f;
                if inp.options.wwr.is_active() {
                    for (p, &sw) in sw_buf.iter().enumerate() {
                        let (idx, n0f) = (m * np + p, es.n0[m * np + p].val());
                        let i0 = inv_f / n0f;
                        ct.d_sc_path[idx] += bds * es.sb[idx].val() * i0;
                        ct.d_sb_path[idx] += bds * es.sc[idx].val() * i0;
                        ct.beta_n0[idx] -= bds * (sw.val() - w0f) * i0 / n0f;
                    }
                }
                if sig.val() > 0.0 {
                    let mc = wm.val() * dsc * inv_f / sig.val();
                    if mc != 0.0 {
                        let mg = dv_buf.iter().map(|&d| mc * d.val()).sum::<f64>() * inv_f;
                        for (p, &d) in dv_buf.iter().enumerate() {
                            let g = mc * d.val() - mg;
                            ct.alpha_v[m * np + p] += g;
                            ct.cf_cot[m * np + p] += g;
                            if m > 0 && inp.exp_to_sim[m - 1] != 0 {
                                ct.alpha_v[(m - 1) * np + p] -= g;
                            }
                        }
                    }
                }
            }
            Ok((dim_m, wm * dim_m))
        }
        MvaDimMode::ConditionalRegression {
            regression_degree: deg,
            basis_kind: bk,
            ridge_lambda: rl,
        } => {
            let mw = inp.market.im_funding_spread * dt_t;
            let (st_sl, n0_sl) = (
                &es.exp_states[m * np * inp.dim..(m + 1) * np * inp.dim],
                &es.n0[m * np..(m + 1) * np],
            );
            if let Some(ct) = cot_tot {
                let (st_f, dv_f, n0_f, sw_f) =
                    (vals(st_sl), vals(dv_buf), vals(n0_sl), vals(sw_buf));
                let tr_f = euler.as_ref().map(|eu| map_v(&eu.dv_buf, |r| vals(r)));
                let reg = fit_conditional_dim_regression_weighted_f64(
                    &st_f,
                    np,
                    inp.dim,
                    &dv_f,
                    tr_f.as_deref(),
                    &n0_f,
                    Some(&sw_f),
                    dsc,
                    mw.val(),
                    deg,
                    bk,
                    rl,
                )?;
                ct.d_im += dt * reg.disc_eim;
                for p in 0..np {
                    let (idx, g) = (m * np + p, reg.d_dv[p]);
                    ct.alpha_v[idx] += g;
                    ct.cf_cot[idx] += g;
                    if m > 0 && inp.exp_to_sim[m - 1] != 0 {
                        ct.alpha_v[(m - 1) * np + p] -= g;
                    } else {
                        ct.alpha_t0 -= g;
                    }
                    ct.beta_n0[idx] += reg.d_n0[p];
                    let id = reg.im_path[p] / n0_f[p];
                    ct.d_sc_path[idx] += inv_f * mw.val() * es.sb[idx].val() * id;
                    ct.d_sb_path[idx] += inv_f * mw.val() * es.sc[idx].val() * id;
                }
                ct.gamma_state[m * np * inp.dim..(m + 1) * np * inp.dim]
                    .copy_from_slice(&reg.d_state);
                if let Some(eu) = euler.as_mut() {
                    for (ti, &v) in reg.trade_disc_im.iter().enumerate() {
                        eu.comp[ti][5].push(mw * T::from_f64(v));
                    }
                }
                Ok((T::from_f64(reg.mean_im), mw * T::from_f64(reg.disc_eim)))
            } else {
                let dvt = euler.as_ref().map(|e| e.dv_buf.as_slice());
                let (mim, dsim, tds) = eval_conditional_regression_dim_weighted_generic(
                    st_sl,
                    np,
                    inp.dim,
                    dv_buf,
                    dvt,
                    n0_sl,
                    Some(sw_buf),
                    dsc,
                    deg,
                    bk,
                    rl,
                )?;
                if let Some(eu) = euler.as_mut() {
                    for (ti, &v) in tds.iter().enumerate() {
                        eu.comp[ti][5].push(mw * v);
                    }
                }
                Ok((mim, mw * dsim))
            }
        }
    }
}

fn aggregate_enhanced<T: Real>(
    inp: &AggInputs<'_, T>,
    record_cot: bool,
) -> Result<(CgXvaEnhancedValuation<T>, Option<Pass1CotRecorder>), CamAmcCubeError> {
    let (nt, np) = (inp.times.len(), inp.config.n_paths);
    let (inv_f, inv_np) = (1.0 / np as f64, T::from_f64(1.0 / np as f64));
    let is_cond = matches!(
        inp.config.dim_mode,
        MvaDimMode::ConditionalRegression { .. }
    );
    let len = if record_cot { nt * np } else { 0 };

    let mut c_all = path_buffer(nt, np, 1, T::zero())?;
    let n_csa = if inp.options.csa.is_some() { len } else { 0 };
    let mut ctape = CsaTape {
        th: vec![0.0; n_csa],
        dmta: vec![0.0; n_csa],
        vlag: vec![0.0; n_csa],
        icall: vec![false; n_csa],
    };
    if let Some(csa) = &inp.options.csa {
        build_csa_balances(
            csa,
            inp.v_t0,
            inp.v_all,
            np,
            &mut c_all,
            |idx, vl, d, step, _| {
                if record_cot {
                    let (slope, dm) = step.partials(d);
                    ctape.vlag[idx] = vl.val();
                    ctape.th[idx] = slope.val();
                    ctape.dmta[idx] = dm;
                    ctape.icall[idx] = d.val() >= 0.0;
                }
            },
        );
    } else if let Some(h) = inp.market.csa_threshold {
        for i in 0..(nt * np) {
            let v = inp.v_all[i];
            c_all[i] = v - if v.val() > h.val() {
                h
            } else if v.val() < -h.val() {
                -h
            } else {
                v
            };
        }
    }

    let (cn, cp, n_fx) = if record_cot {
        (nt, np, inp.market.fx_spots.len())
    } else {
        (0, 0, 0)
    };
    let mut cot_cva = MetricCotangents::zeros(cn, cp, inp.dim, n_fx, false);
    let mut cot_tot = MetricCotangents::zeros(cn, cp, inp.dim, n_fx, is_cond);
    let [mut be_cva, mut be_tot, mut bc_tot] = [0; 3].map(|_| vec![0.0; len]);
    let [mut epe, mut ene, mut ecol, mut dim_p, mut erwa] = [0; 5].map(|_| Vec::with_capacity(nt));
    let [
        mut cva,
        mut dva,
        mut fca,
        mut fba,
        mut colva,
        mut mva,
        mut kva,
    ] = [T::zero(); 7];
    let mut euler = inp
        .euler
        .as_ref()
        .map(|e| EulerAccum::<T>::new(e.t0_tr.len(), nt, np));
    let [mut dv_buf, mut sw_buf] = [0; 2].map(|_| vec![T::zero(); np]);
    let (has_csa, lag, csa_sp, inc_cf) =
        inp.options
            .csa
            .as_ref()
            .map_or((false, 0, T::zero(), false), |c| {
                (
                    true,
                    c.mpor_steps,
                    c.csa_spread,
                    c.include_mpor_cashflow_gap,
                )
            });
    let has_kva = inp.options.kva.is_some();
    let (k_nh, k_cr, k_rt, k_rw, k_al) =
        inp.options
            .kva
            .as_ref()
            .map_or((T::zero(), T::zero(), T::zero(), T::zero(), 0.0), |ks| {
                let nh = ks.hurdle_rate - ks.capital_funding_spread;
                (
                    nh,
                    ks.capital_ratio,
                    nh * ks.capital_ratio,
                    ks.ccr_risk_weight + ks.cva_risk_weight,
                    ks.alpha,
                )
            });
    let (mkt, es) = (inp.market, inp.es);
    let (lgdc, lgdo, bor, lnd) = (
        mkt.lgd_counterparty.val(),
        mkt.lgd_own.val(),
        mkt.funding_borrow_spread.val(),
        mkt.funding_lend_spread.val(),
    );
    let mut prev_t = 0.0_f64;

    for (m, &t_m) in inp.times.iter().enumerate() {
        let (dt, dt_t, a_m) = (t_m - prev_t, T::from_f64(t_m - prev_t), inp.addon_agg[m]);
        let mut exposures = [ExposureSum::new(); 2];
        let [mut sc, mut sr] = [ExposureSum::new(); 2];
        let [mut scva, mut sdva, mut sfca, mut sfba, mut scol, mut skva] = [ExposureSum::new(); 6];

        for p in 0..np {
            let idx = m * np + p;
            let (v, cf, n0, cv) = (inp.v_all[idx], inp.cf_all[idx], es.n0[idx], c_all[idx]);
            let dv = clean_pnl(
                v,
                cf,
                if m == 0 {
                    inp.v_t0
                } else {
                    inp.v_all[(m - 1) * np + p]
                },
            );
            dv_buf[p] = dv;
            let cfu = eval_unpaid_cf(
                inc_cf,
                lag,
                m,
                p,
                np,
                n0,
                inp.cf_all,
                inp.cf_date_all,
                &es.n0,
                0,
            );
            let exp = closeout_exposure(v, cv, cfu);
            sc.push(cv);
            accumulate_discounted_exposure(&mut exposures, exp, dv, n0, None)?;
            let (sc_c, sb_c) = (es.sc[idx], es.sb[idx]);
            let (sc_p, sb_p) = if m == 0 {
                (T::one(), T::one())
            } else {
                (es.sc[(m - 1) * np + p], es.sb[(m - 1) * np + p])
            };
            let (scsb, dsc, dsb) = (sc_c * sb_c, es.dc.at(m, idx), es.db.at(m, idx));
            sw_buf[p] = scsb;
            let (ead, de_ead, dpe, dpa) = if has_kva {
                eval_saccr_ead(exp, a_m, k_al)
            } else {
                (T::zero(), T::zero(), T::zero(), T::zero())
            };
            let rwa = if has_kva { k_rw * ead } else { T::zero() };
            sr.push(rwa);
            let w = EulerStepWeights {
                w_cva: mkt.lgd_counterparty * sb_p * dsc / n0,
                w_dva: mkt.lgd_own * sc_p * dsb / n0,
                w_fca: mkt.funding_borrow_spread * scsb * dt_t / n0,
                w_fba: mkt.funding_lend_spread * scsb * dt_t / n0,
                w_col: csa_sp * scsb * dt_t / n0,
                w_kva: k_rt * scsb * dt_t / n0,
                kva_rwa_alpha: k_rw * T::from_f64(k_al),
                d_pfe_de: dpe,
                d_pfe_da: dpa,
            };
            if dt > 0.0 {
                if exp.val() > 0.0 {
                    scva.push(w.w_cva * exp);
                    sfca.push(w.w_fca * exp);
                } else if exp.val() < 0.0 {
                    sdva.push(w.w_dva * (-exp));
                    sfba.push(w.w_fba * (-exp));
                }
                if has_csa {
                    scol.push(w.w_col * cv);
                }
                if has_kva {
                    skva.push(w.w_kva * rwa);
                }
                if record_cot {
                    let (ev, n0f, cvf) = (exp.val(), n0.val(), cv.val());
                    let (in0, in02, idt) = (1.0 / n0f, 1.0 / (n0f * n0f), inv_f * dt);
                    let (scc, sbc, scp, sbp, sf, dscf, dsbf) = (
                        sc_c.val(),
                        sb_c.val(),
                        sc_p.val(),
                        sb_p.val(),
                        scsb.val(),
                        dsc.val(),
                        dsb.val(),
                    );
                    let (cc, ct) = (&mut cot_cva, &mut cot_tot);
                    let add_scsb = |ct: &mut MetricCotangents, rate: f64, qty: f64| {
                        let q = qty * in0;
                        ct.beta_n0[idx] -= idt * rate * sf * qty * in02;
                        ct.d_sc_path[idx] += idt * rate * sbc * q;
                        ct.d_sb_path[idx] += idt * rate * scc * q;
                    };
                    if ev > 0.0 {
                        let q = ev * in0;
                        let (dec, dnc, dscc) = (
                            inv_f * w.w_cva.val(),
                            -inv_f * lgdc * sbp * dscf * ev * in02,
                            -inv_f * lgdc * sbp * q,
                        );
                        be_cva[idx] += dec;
                        cc.beta_n0[idx] += dnc;
                        cc.d_sc_path[idx] += dscc;
                        be_tot[idx] += dec + inv_f * w.w_fca.val();
                        ct.beta_n0[idx] += dnc;
                        ct.d_sc_path[idx] += dscc;
                        add_scsb(ct, bor, ev);
                        ct.d_borrow += idt * sf * q;
                        if m > 0 {
                            let pi = (m - 1) * np + p;
                            let (dc, db) = (inv_f * lgdc * sbp * q, inv_f * lgdc * dscf * q);
                            cc.d_sc_path[pi] += dc;
                            cc.d_sb_path[pi] += db;
                            ct.d_sc_path[pi] += dc;
                            ct.d_sb_path[pi] += db;
                        }
                    } else if ev < 0.0 {
                        let (en, r) = (-ev, -ev * in0);
                        be_tot[idx] += inv_f * (w.w_dva.val() + w.w_fba.val());
                        ct.beta_n0[idx] += inv_f * lgdo * scp * dsbf * en * in02;
                        ct.d_sb_path[idx] += inv_f * lgdo * scp * r;
                        add_scsb(ct, -lnd, en);
                        ct.d_lend -= idt * sf * r;
                        if m > 0 {
                            let pi = (m - 1) * np + p;
                            ct.d_sb_path[pi] -= inv_f * lgdo * scp * r;
                            ct.d_sc_path[pi] -= inv_f * lgdo * dsbf * r;
                        }
                    }
                    if has_csa {
                        bc_tot[idx] += inv_f * w.w_col.val();
                        add_scsb(ct, csa_sp.val(), cvf);
                        ct.csa.d_csa_spread += idt * sf * cvf * in0;
                    }
                    if has_kva {
                        let (ck, rd, ef) = (inv_f * w.w_kva.val(), rwa.val() * in0, ead.val());
                        be_tot[idx] += ck * k_rw.val() * de_ead.val();
                        let da = ck * k_rw.val() * k_al * dpa.val();
                        for f in 0..n_fx {
                            ct.d_fx_addon[f] += da * inp.addon_dfx[m * n_fx + f];
                        }
                        add_scsb(ct, k_rt.val(), rwa.val());
                        let dnh = idt * k_cr.val() * sf * rd;
                        ct.kva.d_hurdle_rate += dnh;
                        ct.kva.d_capital_funding_spread -= dnh;
                        ct.kva.d_capital_ratio += idt * k_nh.val() * sf * rd;
                        ct.kva.d_ccr_risk_weight += ck * ef;
                        ct.kva.d_cva_risk_weight += ck * ef;
                    }
                }
            }
            if let (Some(eu), Some(etr)) = (euler.as_mut(), inp.euler.as_ref()) {
                eu.push_path(m, p, dt > 0.0, v, cv, exp, n0, inp, etr, &w);
            }
        }
        let [epe_m, ene_m] = exposures.map(|sum| sum.per_path_with_zeros(inv_np));
        epe.push(epe_m);
        ene.push(ene_m);
        ecol.push(sc.per_path_with_zeros(inv_np));
        erwa.push(sr.per_path_with_zeros(inv_np));
        if let Some(eu) = euler.as_mut() {
            eu.finish_date(m, inv_np);
        }
        let mut dim_m = T::zero();
        if dt > 0.0 {
            cva += scva.per_path_with_zeros(inv_np);
            dva += sdva.per_path_with_zeros(inv_np);
            fca += sfca.per_path_with_zeros(inv_np);
            fba += sfba.per_path_with_zeros(inv_np);
            colva += scol.per_path_with_zeros(inv_np);
            kva += skva.per_path_with_zeros(inv_np);
            if inp.config.mpor_years > 0.0 {
                let (dm, dmva) = eval_mva_step(
                    m,
                    t_m,
                    dt,
                    &mut dv_buf,
                    &sw_buf,
                    inp,
                    &mut euler,
                    record_cot.then_some(&mut cot_tot),
                )?;
                dim_m = dm;
                mva += dmva;
            }
        }
        dim_p.push(dim_m);
        prev_t = t_m;
    }

    let rec = record_cot.then(|| {
        unfold_csa_cotangents(inp, &ctape, &be_cva, None, &mut cot_cva);
        unfold_csa_cotangents(inp, &ctape, &be_tot, Some(&bc_tot), &mut cot_tot);
        Pass1CotRecorder {
            c_all: vals(&c_all),
            cot_cva,
            cot_tot,
        }
    });

    let total_xva = cva - dva + fca - fba + colva + mva + kva;
    let scalars_ok = [inp.v_t0, cva, dva, fca, fba, colva, mva, kva, total_xva]
        .iter()
        .all(|x| x.all_lanes_finite());
    let profiles_ok = [&epe[..], &ene, &ecol, &dim_p, &erwa]
        .iter()
        .all(|s| s.iter().all(|x| x.all_lanes_finite()));
    if !scalars_ok || !profiles_ok {
        return Err(nf_err("enhanced CG-XVA non-finite valuation"));
    }
    let trade_allocations = match (euler, inp.euler.as_ref()) {
        (Some(eu), Some(etr)) => eu.finish(etr.t0_tr, inv_np)?,
        _ => Vec::new(),
    };
    let val = CgXvaEnhancedValuation {
        exposure_times: inp.times.to_vec(),
        discounted_epe: epe,
        discounted_ene: ene,
        expected_collateral: ecol,
        dynamic_im_profile: dim_p,
        expected_rwa_profile: erwa,
        t0_mtm: inp.v_t0,
        cva,
        dva,
        fca,
        fba,
        colva,
        mva,
        kva,
        total_xva,
        trade_allocations,
    };
    Ok((val, rec))
}

fn fold_bermudan_cotangents(
    pols: &[FittedBermudanPolicy],
    times: &[f64],
    e2s: &[usize],
    np: usize,
    n0: &[f64],
    cc: &mut MetricCotangents,
    ct: &mut MetricCotangents,
) -> BermudanFoldedOmegas {
    let (mut t0c, mut t0t) = (cc.alpha_t0, ct.alpha_t0);
    for (m, &t_m) in times.iter().enumerate() {
        if t_m <= time_tol(0.0) {
            t0c += cc.alpha_v[m * np..(m + 1) * np].iter().sum::<f64>();
            t0t += ct.alpha_v[m * np..(m + 1) * np].iter().sum::<f64>();
        }
    }
    fold_bermudan_cotangents_f64(
        pols,
        times,
        e2s,
        np,
        n0,
        t0c,
        t0t,
        &cc.alpha_v,
        &ct.alpha_v,
        Some(&cc.cf_cot),
        &ct.cf_cot,
        Some(&cc.cf_date_cot),
        Some(&ct.cf_date_cot),
        &mut cc.beta_n0,
        &mut ct.beta_n0,
    )
}

// Unified Prefix `Dual<1>` Vol + Correlation + WWR Linearizer

struct PrefixVolCorrBase {
    prop: PropagatorVolJacobians,
    corr_dim: usize,
    corr_pairs: Vec<(usize, usize)>,
    corr_primals: Vec<f64>,
    v_dom_c: Vec<LinearizedScalar>,
    v_dom_b: Vec<LinearizedScalar>,
}

#[allow(clippy::too_many_arguments)]
fn compute_vol_corr_jacobians(
    mkt: &CgXvaMarketInputs<f64>,
    ext: &CgXvaMarketExtensions<f64>,
    wwr: CgXvaWwrSpec,
    inc_corr: bool,
    layout: &VolParamLayout,
    cam_f: &CrossAssetModel<f64>,
    trades: &[CgXvaTradeSpec],
    sim_grid: &[f64],
    times: &[f64],
    build_base: bool,
) -> Result<(Option<PrefixVolCorrBase>, Vec<TradeVolJacEntry>), CamAmcCubeError> {
    let corr_f = ext.resolved_correlation(mkt)?;
    let (mut pairs, mut primals) = (Vec::new(), Vec::new());
    if inc_corr {
        for (i, r) in corr_f.iter().enumerate() {
            for (j, &v) in r.iter().enumerate().skip(i + 1) {
                pairs.push((i, j));
                primals.push(v);
            }
        }
    }
    let init_vd = |opt: Option<usize>| -> Vec<LinearizedScalar> {
        if !build_base {
            return Vec::new();
        }
        opt.map_or_else(Vec::new, |k| {
            map_v(times, |&t| {
                LinearizedScalar::from_primal(compute_cr_v_dom(cam_f, k, t))
            })
        })
    };
    let (mut v_c, mut v_b) = (init_vd(wwr.cpty_cr_idx), init_vd(wwr.own_cr_idx));
    let jac = compute_prefix_vol_corr_jacobians_ext(
        mkt,
        ext,
        layout,
        cam_f,
        trades,
        sim_grid,
        times,
        &pairs,
        build_base,
        |pi, cam_d| {
            for (idx, dst) in [(wwr.cpty_cr_idx, &mut v_c), (wwr.own_cr_idx, &mut v_b)] {
                if let Some(k) = idx {
                    for (m, &t) in times.iter().enumerate() {
                        dst[m].push_deriv(pi, compute_cr_v_dom(cam_d, k, t).d[0]);
                    }
                }
            }
        },
    )?;
    let base = build_base.then_some(PrefixVolCorrBase {
        prop: jac.prop,
        corr_dim: corr_f.len(),
        corr_pairs: pairs,
        corr_primals: primals,
        v_dom_c: v_c,
        v_dom_b: v_b,
    });
    Ok((base, jac.trade_jacs))
}

// 8-Lane SIMD Prefix-Checkpointed Reverse-Mode AAD Sweep (`ArenaTape<F64x8>`)

struct SimdEnvRef<'a> {
    mkt: &'a CgXvaMarketInputs<f64>,
    ext: &'a CgXvaMarketExtensions<f64>,
    opt: &'a CgXvaEnhancedOptions<f64>,
    layout: &'a VolParamLayout,
    pr: &'a PrimalBundle<f64>,
    times: &'a [f64],
    np: usize,
    prefix: &'a PrefixVolCorrBase,
}

type Pass2Result = (
    CgXvaEnhancedGradientBundle,
    CgXvaEnhancedGradientBundle,
    CgXvaEnhancedGradientBundle,
    CgXvaSimdAadDiagnostics,
);

#[allow(clippy::too_many_arguments)]
fn run_pass2_simd(
    env: &SimdEnvRef<'_>,
    trades: &[CgXvaTradeSpec],
    berm: &[FittedBermudanPolicy],
    tjacs: &[TradeVolJacEntry],
    cot_cva: &MetricCotangents,
    cot_tot: &MetricCotangents,
    deal_cva: &MetricCotangents,
    deal_tot: &MetricCotangents,
    omegas: &BermudanFoldedOmegas,
) -> Result<Pass2Result, CamAmcCubeError> {
    let out = run_pass2_simd_core(
        &SimdPass2CoreConfig {
            market: env.mkt,
            extensions: env.ext,
            cam: &env.pr.cam,
            curves: &env.pr.curves,
            layout: env.layout,
            grid: &env.pr.grid,
            trades,
            berm_policies: berm,
            exposure_times: env.times,
            n_paths: env.np,
            prop_jacs: &env.prefix.prop,
            trade_jacs: tjacs,
            omega_cva: &omegas.cva,
            omega_tot: &omegas.tot,
            omega_t0: &omegas.t0,
            corr_dim: env.prefix.corr_dim,
            corr_pairs: &env.prefix.corr_pairs,
            corr_primals: &env.prefix.corr_primals,
            cpty_cr_idx: env.opt.wwr.cpty_cr_idx,
            own_cr_idx: env.opt.wwr.own_cr_idx,
            v_dom_c: &env.prefix.v_dom_c,
            v_dom_b: &env.prefix.v_dom_b,
            need_cf_date: env.opt.need_cf_date(),
        },
        &SimdPass2MetricWeights {
            alpha_v: &deal_cva.alpha_v,
            beta_n0: &cot_cva.beta_n0,
            cf_cot: Some(&deal_cva.cf_cot),
            cf_date_cot: &deal_cva.cf_date_cot,
            d_sc_path: &cot_cva.d_sc_path,
            d_sb_path: &cot_cva.d_sb_path,
            gamma_state: &[],
            d_df0: &[],
            d_sc0: &cot_cva.d_sc0,
            d_sb0: &cot_cva.d_sb0,
            alpha_t0: deal_cva.alpha_t0,
            d_borrow: 0.0,
            d_lend: 0.0,
            d_im: 0.0,
            d_fx_addon: &[],
        },
        &SimdPass2MetricWeights {
            alpha_v: &deal_tot.alpha_v,
            beta_n0: &cot_tot.beta_n0,
            cf_cot: Some(&deal_tot.cf_cot),
            cf_date_cot: &deal_tot.cf_date_cot,
            d_sc_path: &cot_tot.d_sc_path,
            d_sb_path: &cot_tot.d_sb_path,
            gamma_state: &cot_tot.gamma_state,
            d_df0: &cot_tot.d_df0,
            d_sc0: &cot_tot.d_sc0,
            d_sb0: &cot_tot.d_sb0,
            alpha_t0: deal_tot.alpha_t0,
            d_borrow: cot_tot.d_borrow,
            d_lend: cot_tot.d_lend,
            d_im: cot_tot.d_im,
            d_fx_addon: &cot_tot.d_fx_addon,
        },
    )?;
    if !cot_cva.csa.all_finite() || !cot_tot.csa.all_finite() || !cot_tot.kva.all_finite() {
        return Err(nf_err("non-finite CSA/KVA gradient"));
    }
    Ok((
        CgXvaEnhancedGradientBundle {
            ext: out.cva,
            d_correlation: out.d_corr_cva,
            csa: cot_cva.csa,
            kva: cot_cva.kva,
        },
        CgXvaEnhancedGradientBundle {
            ext: out.tot,
            d_correlation: out.d_corr_tot,
            csa: cot_tot.csa,
            kva: cot_tot.kva,
        },
        CgXvaEnhancedGradientBundle {
            ext: out.t0,
            d_correlation: out.d_corr_t0,
            csa: CgXvaCsaGradients::default(),
            kva: CgXvaKvaGradients::default(),
        },
        out.diagnostics,
    ))
}

type FullPassBundle = (
    PrimalBundle<f64>,
    VolParamLayout,
    Vec<f64>,
    MetricCotangents,
    MetricCotangents,
    PrefixVolCorrBase,
    Pass2Result,
);

fn run_full_simd_aad(
    config: &CgXvaConfig,
    mkt: &CgXvaMarketInputs<f64>,
    ext: &CgXvaMarketExtensions<f64>,
    opt: &CgXvaEnhancedOptions<f64>,
    trades: &[CgXvaTradeSpec],
    times: &[f64],
    cache_extra_times: Option<&[f64]>,
) -> Result<FullPassBundle, CamAmcCubeError> {
    let layout = VolParamLayout::build(mkt, ext);
    let mut primal = eval_primal_bundle(
        config,
        mkt,
        ext,
        opt,
        trades,
        times,
        cache_extra_times.map_or(Evaluation::Adjoint, Evaluation::Cache),
    )?;
    let mut rec = primal.rec.take().unwrap();
    let (raw_cva, raw_tot) = (rec.cot_cva.clone(), rec.cot_tot.clone());
    let omegas = fold_bermudan_cotangents(
        &primal.eval.berm_policies,
        times,
        &primal.grid.exp_to_sim,
        config.n_paths,
        &primal.es.n0,
        &mut rec.cot_cva,
        &mut rec.cot_tot,
    );
    let inc_corr = opt.compute_correlation_sensitivities || opt.wwr.is_active();
    let (pref_opt, tjacs) = compute_vol_corr_jacobians(
        mkt,
        ext,
        opt.wwr,
        inc_corr,
        &layout,
        &primal.cam,
        trades,
        &primal.grid.times,
        times,
        true,
    )?;
    let prefix = pref_opt.unwrap();
    let env = SimdEnvRef {
        mkt,
        ext,
        opt,
        layout: &layout,
        pr: &primal,
        times,
        np: config.n_paths,
        prefix: &prefix,
    };
    let p2 = run_pass2_simd(
        &env,
        trades,
        &primal.eval.berm_policies,
        &tjacs,
        &rec.cot_cva,
        &rec.cot_tot,
        &rec.cot_cva,
        &rec.cot_tot,
        &omegas,
    )?;
    Ok((primal, layout, rec.c_all, raw_cva, raw_tot, prefix, p2))
}

/// Computes enhanced CG-XVA valuation and exact 8-lane SIMD prefix-checkpointed AAD gradients
/// (`ArenaTape<F64x8>` + `SimdAdjointAccumulator`) with MPoR-CSA, correlated `CrLgm1f` WWR/RWR,
/// pathwise SA-CCR `KVA`, single-pass Pykhtin–Rosen Euler allocation, and optional pullbacks.
pub fn try_compute_cg_xva_enhanced_simd_aad_greeks(
    config: &CgXvaConfig,
    market: &CgXvaMarketInputs<f64>,
    extensions: &CgXvaMarketExtensions<f64>,
    options: &CgXvaEnhancedOptions<f64>,
    trades: &[CgXvaTradeSpec],
    exposure_times: &[f64],
    pullback: Option<CgXvaParPullback<'_>>,
) -> Result<CgXvaEnhancedSimdAadReport, CamAmcCubeError> {
    SimdTapeScope::rollback_on_err(|| {
        if let Some(p) = pullback {
            validate_pullback(market, p)?;
        }
        let (primal, _, _, _, _, _, (cva, tot, t0, diag)) = run_full_simd_aad(
            config,
            market,
            extensions,
            options,
            trades,
            exposure_times,
            None,
        )?;
        let mut rep = CgXvaEnhancedSimdAadReport {
            valuation: primal.valuation,
            cva_gradients: cva,
            total_xva_gradients: tot,
            t0_mtm_gradients: t0,
            par_quote_sensitivities: None,
            par_swaption_vegas: None,
            diagnostics: diag,
        };
        rep.attach_pullbacks(market, extensions, pullback)?;
        Ok(rep)
    })
}

// Cached Pre-Deal Incremental Delta-XVA + O(N_deal) 8-Lane SIMD AAD

#[derive(Clone, Copy, Debug)]
enum BaseParam {
    Zero(usize, usize),
    Fx(usize),
    Vol(usize),
    InfZ(usize, usize),
    CrH(usize, usize),
    Corr(usize, usize),
}
struct BaseJacobianCache {
    params: Vec<BaseParam>,
    dv_t0: Vec<f64>,
    dv: Vec<Vec<f64>>,
    dcf: Vec<Vec<f64>>,
    dcfd: Vec<Vec<f64>>,
}

#[allow(clippy::too_many_arguments)]
fn build_base_jacobians_d8(
    config: &CgXvaConfig,
    mkt: &CgXvaMarketInputs<f64>,
    ext: &CgXvaMarketExtensions<f64>,
    layout: &VolParamLayout,
    grid: &CgSimulationGrid<f64>,
    base_trades: &[CgXvaTradeSpec],
    berm: &[FittedBermudanPolicy],
    times: &[f64],
    corr_pairs: &[(usize, usize)],
    need_cfd: bool,
) -> Result<BaseJacobianCache, CamAmcCubeError> {
    let mut params = Vec::new();
    for (c, crv) in mkt.zero_curves.iter().enumerate() {
        params.extend((0..crv.zero_rates.len()).map(|j| BaseParam::Zero(c, j)));
    }
    params.extend((0..mkt.fx_spots.len()).map(BaseParam::Fx));
    params.extend((0..layout.total_vols).map(BaseParam::Vol));
    for (i, inf) in ext.inflation_factors.iter().enumerate() {
        params.extend((0..inf.zero_curve.zero_rates.len()).map(|j| BaseParam::InfZ(i, j)));
    }
    for (k, cr) in ext.credit_factors.iter().enumerate() {
        params.extend((0..cr.hazard_curve.hazard_rates.len()).map(|j| BaseParam::CrH(k, j)));
    }
    params.extend(corr_pairs.iter().map(|&(i, j)| BaseParam::Corr(i, j)));

    let (n_p, len) = (params.len(), times.len() * config.n_paths);
    let mut dv_t0 = vec![0.0; n_p];
    let [mut dv, mut dcf] = [0; 2].map(|_| vec![vec![0.0; len]; n_p]);
    let mut dcfd = vec![vec![0.0; len]; if need_cfd { n_p } else { 0 }];
    if base_trades.is_empty() {
        return Ok(BaseJacobianCache {
            params,
            dv_t0,
            dv,
            dcf,
            dcfd,
        });
    }

    let (corr_f, fb) = (
        ext.resolved_correlation(mkt)?,
        (!berm.is_empty()).then_some(berm),
    );
    for bs in (0..n_p).step_by(DUAL_BATCH) {
        let bl = (n_p - bs).min(DUAL_BATCH);
        let (mut md, mut ed) = (
            lift_market_dual::<DUAL_BATCH>(mkt),
            lift_ext_dual::<DUAL_BATCH>(ext),
        );
        let mut vd = map_v(&layout.primal_values, |&v| {
            Dual::<DUAL_BATCH>::from_value(v)
        });
        let mut cd = map_v(&corr_f, |r| {
            map_v(r, |&v| Dual::<DUAL_BATCH>::from_value(v))
        });
        for l in 0..bl {
            match params[bs + l] {
                BaseParam::Zero(c, j) => {
                    md.zero_curves[c].zero_rates[j] =
                        Dual::variable(mkt.zero_curves[c].zero_rates[j], l)
                }
                BaseParam::Fx(f) => md.fx_spots[f] = Dual::variable(mkt.fx_spots[f], l),
                BaseParam::Vol(v) => vd[v] = Dual::variable(layout.primal_values[v], l),
                BaseParam::InfZ(i, j) => {
                    ed.inflation_factors[i].zero_curve.zero_rates[j] =
                        Dual::variable(ext.inflation_factors[i].zero_curve.zero_rates[j], l)
                }
                BaseParam::CrH(k, j) => {
                    ed.credit_factors[k].hazard_curve.hazard_rates[j] =
                        Dual::variable(ext.credit_factors[k].hazard_curve.hazard_rates[j], l)
                }
                BaseParam::Corr(i, j) => {
                    let v = Dual::variable(corr_f[i][j], l);
                    (cd[i][j], cd[j][i]) = (v, v);
                }
            }
        }
        let (cs_d, inf_d, cam_d) =
            build_curves_and_cam_ext_with_flat_vols_and_corr(&md, &ed, layout, &vd, cd)?;
        let pc_d = TradeEvalPrecomp::build(&cam_d, &inf_d, &ed, base_trades, times)?;
        let g_d =
            CgSimulationGrid::from_sim_grid(config, grid.times.clone(), times, &cam_d, &cs_d)?;
        let (st_d, nm_d) = g_d.simulate(&cam_d, &cs_d, &cam_d.initial_state())?;
        let pctx = PathEvalCtx {
            cam: &cam_d,
            curves: &cs_d,
            precomp: &pc_d,
            market_f64: mkt,
            ext_f64: ext,
            grid: &g_d,
            times,
            np: config.n_paths,
            states: &st_d,
            nums: &nm_d,
        };
        let ev_d = eval_trades_on_paths(&pctx, base_trades, fb, need_cfd, false, false)?;
        for l in 0..bl {
            let k = bs + l;
            dv_t0[k] = ev_d.t0_mtm.d[l];
            for idx in 0..len {
                dv[k][idx] = ev_d.v_all[idx].d[l];
                dcf[k][idx] = ev_d.cf_all[idx].d[l];
                if need_cfd {
                    dcfd[k][idx] = ev_d.cf_date_all[idx].d[l];
                }
            }
        }
    }
    Ok(BaseJacobianCache {
        params,
        dv_t0,
        dv,
        dcf,
        dcfd,
    })
}

fn apply_base_cross_terms(
    b: &mut CgXvaEnhancedGradientBundle,
    dc: &MetricCotangents,
    jac: &BaseJacobianCache,
    layout: &VolParamLayout,
    need_cfd: bool,
) {
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(&a, &c)| a * c).sum::<f64>();
    for (k, &p) in jac.params.iter().enumerate() {
        let mut c = dc.alpha_t0 * jac.dv_t0[k]
            + dot(&dc.alpha_v, &jac.dv[k])
            + dot(&dc.cf_cot, &jac.dcf[k]);
        if need_cfd {
            c += dot(&dc.cf_date_cot, &jac.dcfd[k]);
        }
        if c == 0.0 {
            continue;
        }
        match p {
            BaseParam::Zero(ccy, j) => b.ext.base.d_zero_rates[ccy][j] += c,
            BaseParam::Fx(f) => b.ext.base.d_fx_spots[f] += c,
            BaseParam::Vol(vi) => {
                if vi < layout.fx_start {
                    for (ccy, &(st, cnt, is_g)) in layout.ir_ranges.iter().enumerate() {
                        if vi >= st && vi < st + cnt {
                            b.ext.base.d_ir_vols[ccy] += c;
                            if is_g {
                                b.ext.d_ir_lgm_alphas[ccy][vi - st] += c;
                            }
                            break;
                        }
                    }
                } else if vi < layout.inf_start {
                    b.ext.base.d_fx_vols[vi - layout.fx_start] += c;
                } else if vi < layout.cr_start {
                    b.ext.d_inf_vols[vi - layout.inf_start] += c;
                } else {
                    b.ext.d_cr_vols[vi - layout.cr_start] += c;
                }
            }
            BaseParam::InfZ(i, j) => b.ext.d_inf_zero_rates[i][j] += c,
            BaseParam::CrH(i, j) => b.ext.d_cr_hazard_rates[i][j] += c,
            BaseParam::Corr(i, j) if !b.d_correlation.is_empty() => {
                b.d_correlation[i][j] += c;
                b.d_correlation[j][i] += c;
            }
            BaseParam::Corr(_, _) => {}
        }
    }
}

type CombinedDealEval = (
    CgXvaEnhancedValuation<f64>,
    Option<Pass1CotRecorder>,
    Vec<FittedBermudanPolicy>,
);

/// Reusable base-book netting-set cache storing base-book pathwise `v_base`, `cf_base`, `n0`,
/// survival `s_c`/`s_b`, CSA balance `c_base`, and cached base pathwise Jacobians so evaluating
/// incremental $\Delta\mathrm{XVA} = \mathrm{XVA}(\text{base}\cup\text{deal}) - \mathrm{XVA}(\text{base})$
/// and its 8-lane SIMD AAD gradients costs only $O(N_{\text{deal}})$ trade pricing.
pub struct CgXvaBaseNettingCache {
    config: CgXvaConfig,
    market: CgXvaMarketInputs<f64>,
    extensions: CgXvaMarketExtensions<f64>,
    options: CgXvaEnhancedOptions<f64>,
    exposure_times: Vec<f64>,
    base_trade_count: usize,
    primal: PrimalBundle<f64>,
    layout: VolParamLayout,
    c_base: Vec<f64>,
    base_cot_cva_raw: MetricCotangents,
    base_cot_tot_raw: MetricCotangents,
    base_cva_gradients: CgXvaEnhancedGradientBundle,
    base_total_xva_gradients: CgXvaEnhancedGradientBundle,
    base_t0_mtm_gradients: CgXvaEnhancedGradientBundle,
    prefix_base: PrefixVolCorrBase,
    base_jacs: BaseJacobianCache,
}

impl CgXvaBaseNettingCache {
    pub fn try_build(
        config: &CgXvaConfig,
        mkt: &CgXvaMarketInputs<f64>,
        ext: &CgXvaMarketExtensions<f64>,
        opt: &CgXvaEnhancedOptions<f64>,
        base: &[CgXvaTradeSpec],
        times: &[f64],
    ) -> Result<Self, CamAmcCubeError> {
        Self::try_build_with_extra_sim_times(config, mkt, ext, opt, base, times, &[])
    }
    /// Include additional reset, exercise and payment times needed by prospective deals.
    /// Deals that would add a simulation step or change its canonical date are rejected.
    pub fn try_build_with_extra_sim_times(
        config: &CgXvaConfig,
        mkt: &CgXvaMarketInputs<f64>,
        ext: &CgXvaMarketExtensions<f64>,
        opt: &CgXvaEnhancedOptions<f64>,
        base: &[CgXvaTradeSpec],
        times: &[f64],
        extra_times: &[f64],
    ) -> Result<Self, CamAmcCubeError> {
        SimdTapeScope::rollback_on_err(|| {
            let (primal, layout, c_base, raw_cva, raw_tot, prefix_base, (cva, tot, t0, _)) =
                run_full_simd_aad(config, mkt, ext, opt, base, times, Some(extra_times))?;
            let base_jacs = build_base_jacobians_d8(
                config,
                mkt,
                ext,
                &layout,
                &primal.grid,
                base,
                &primal.eval.berm_policies,
                times,
                &prefix_base.corr_pairs,
                opt.need_cf_date(),
            )?;
            Ok(Self {
                config: config.clone(),
                market: mkt.clone(),
                extensions: ext.clone(),
                options: opt.clone(),
                exposure_times: times.to_vec(),
                base_trade_count: base.len(),
                primal,
                layout,
                c_base,
                base_cot_cva_raw: raw_cva,
                base_cot_tot_raw: raw_tot,
                base_cva_gradients: cva,
                base_total_xva_gradients: tot,
                base_t0_mtm_gradients: t0,
                prefix_base,
                base_jacs,
            })
        })
    }

    pub fn n_paths(&self) -> usize {
        self.config.n_paths
    }
    pub fn base_trade_count(&self) -> usize {
        self.base_trade_count
    }
    ref_getters!(
        base_valuation -> CgXvaEnhancedValuation<f64> : primal.valuation;
        exposure_times -> [f64] : exposure_times;
        sim_grid -> [f64] : primal.grid.times;
        v_base -> [f64] : primal.eval.v_all;
        cf_base -> [f64] : primal.eval.cf_all;
        n0 -> [f64] : primal.es.n0;
        s_c -> [f64] : primal.es.sc;
        s_b -> [f64] : primal.es.sb;
        c_base -> [f64] : c_base;
        base_cva_gradients -> CgXvaEnhancedGradientBundle : base_cva_gradients;
        base_total_xva_gradients -> CgXvaEnhancedGradientBundle : base_total_xva_gradients;
        base_t0_mtm_gradients -> CgXvaEnhancedGradientBundle : base_t0_mtm_gradients;
    );

    fn eval_combined_deal(
        &self,
        deal: &[CgXvaTradeSpec],
        deal_addons: Option<&[CgXvaKvaTradeAddonSpec]>,
        record_cot: bool,
    ) -> Result<CombinedDealEval, CamAmcCubeError> {
        let (times, pr) = (&self.exposure_times, &self.primal);
        validate_cg_inputs_ext(&self.config, &self.market, &self.extensions, deal, times)?;
        for t in raw_sim_times(deal, times) {
            // A fresh sorted union retains the earliest date in each cluster.
            // Deduplicating the deal first can hide a new step behind an exposure date.
            let i = pr.grid.times.partition_point(|&g| g <= t);
            if i == 0 || !same_sim_time(pr.grid.times[i - 1], t) {
                return Err(cfg_err(format!(
                    "pre-deal time {t} missing from cached sim_grid"
                )));
            }
        }
        let need_cfd = self.options.need_cf_date();
        let (addon_comb, addon_dfx_comb) = if let Some(ks) = &self.options.kva {
            let mut ks_d = ks.clone();
            if let Some(ex) = deal_addons {
                if ex.len() != deal.len() {
                    return Err(cfg_err("deal_kva_addons length mismatch"));
                }
                for (i, a) in ex.iter().enumerate() {
                    a.validate(&format!("deal_kva_addons[{i}]"))?;
                }
                ks_d.trade_addons = ex.to_vec();
            } else {
                ks_d.trade_addons.clear();
            }
            let (_, ad, ad_dfx) = build_addon_schedule(
                Some(&ks_d),
                deal,
                &self.market,
                &self.extensions,
                times,
                self.options.csa.is_some() || self.market.csa_threshold.is_some(),
                self.config.mpor_years,
            );
            (add_v(&pr.addon_agg, &ad), add_v(&pr.addon_dfx, &ad_dfx))
        } else {
            (
                vec![0.0; times.len()],
                vec![0.0; times.len() * self.market.fx_spots.len()],
            )
        };
        let dpc = TradeEvalPrecomp::build(&pr.cam, &pr.inf_curves, &self.extensions, deal, times)?;
        let pctx = PathEvalCtx {
            cam: &pr.cam,
            curves: &pr.curves,
            precomp: &dpc,
            market_f64: &self.market,
            ext_f64: &self.extensions,
            grid: &pr.grid,
            times,
            np: self.config.n_paths,
            states: &pr.states,
            nums: &pr.nums,
        };
        let dev = eval_trades_on_paths(&pctx, deal, None, need_cfd, false, true)?;
        let columns = 2 + usize::from(need_cfd);
        let combine = |x: &[f64], y: &[f64], col: usize| {
            x.iter()
                .zip(y)
                .enumerate()
                .map(|(i, (&a, &b))| {
                    combine_marks(
                        a,
                        b,
                        pr.eval
                            .path_low
                            .get(columns * i + col)
                            .copied()
                            .unwrap_or(0.),
                        dev.path_low.get(columns * i + col).copied().unwrap_or(0.),
                    )
                })
                .collect::<Vec<_>>()
        };
        let vc = combine(&pr.eval.v_all, &dev.v_all, 0);
        let cfc = combine(&pr.eval.cf_all, &dev.cf_all, 1);
        let cfdc = combine(&pr.eval.cf_date_all, &dev.cf_date_all, 2);
        let agg_in = AggInputs {
            config: &self.config,
            market: &self.market,
            options: &self.options,
            curves: &pr.curves,
            times,
            exp_to_sim: &pr.grid.exp_to_sim,
            dim: pr.cam.state_dim(),
            es: &pr.es,
            v_t0: combine_marks(pr.eval.t0_mtm, dev.t0_mtm, pr.eval.t0_low, dev.t0_low),
            v_all: &vc,
            cf_all: &cfc,
            cf_date_all: &cfdc,
            addon_agg: &addon_comb,
            addon_dfx: &addon_dfx_comb,
            euler: None,
        };
        let (valuation, rec) = aggregate_enhanced(&agg_in, record_cot)?;
        Ok((valuation, rec, dev.berm_policies))
    }

    pub fn try_evaluate_incremental_xva(
        &self,
        deal: &[CgXvaTradeSpec],
        deal_addons: Option<&[CgXvaKvaTradeAddonSpec]>,
    ) -> Result<CgXvaIncrementalValuation, CamAmcCubeError> {
        let (comb_val, _, _) = self.eval_combined_deal(deal, deal_addons, false)?;
        Ok(CgXvaIncrementalValuation::from_pair(
            self.primal.valuation.clone(),
            comb_val,
        ))
    }

    pub fn try_compute_incremental_xva_simd_aad(
        &self,
        deal: &[CgXvaTradeSpec],
        deal_addons: Option<&[CgXvaKvaTradeAddonSpec]>,
        pb: Option<CgXvaParPullback<'_>>,
    ) -> Result<CgXvaIncrementalSimdAadReport, CamAmcCubeError> {
        SimdTapeScope::rollback_on_err(|| {
            if let Some(p) = pb {
                validate_pullback(&self.market, p)?;
            }
            let (comb_val, rec_opt, comb_berm) =
                self.eval_combined_deal(deal, deal_addons, true)?;
            let mut rec = rec_opt.unwrap();
            let (pr, times, need_cfd) = (
                &self.primal,
                &self.exposure_times,
                self.options.need_cf_date(),
            );
            let omegas = fold_bermudan_cotangents(
                &comb_berm,
                times,
                &pr.grid.exp_to_sim,
                self.config.n_paths,
                &pr.es.n0,
                &mut rec.cot_cva,
                &mut rec.cot_tot,
            );
            let (dc_cva, dc_tot) = (
                rec.cot_cva.sub(&self.base_cot_cva_raw),
                rec.cot_tot.sub(&self.base_cot_tot_raw),
            );
            let (_, djacs) = compute_vol_corr_jacobians(
                &self.market,
                &self.extensions,
                self.options.wwr,
                !self.prefix_base.corr_pairs.is_empty(),
                &self.layout,
                &pr.cam,
                deal,
                &pr.grid.times,
                times,
                false,
            )?;
            let env = SimdEnvRef {
                mkt: &self.market,
                ext: &self.extensions,
                opt: &self.options,
                layout: &self.layout,
                pr,
                times,
                np: self.config.n_paths,
                prefix: &self.prefix_base,
            };
            let (mut cva, mut tot, t0, diag) = run_pass2_simd(
                &env,
                deal,
                &comb_berm,
                &djacs,
                &dc_cva,
                &dc_tot,
                &rec.cot_cva,
                &rec.cot_tot,
                &omegas,
            )?;
            apply_base_cross_terms(&mut cva, &dc_cva, &self.base_jacs, &self.layout, need_cfd);
            apply_base_cross_terms(&mut tot, &dc_tot, &self.base_jacs, &self.layout, need_cfd);
            let mut rep = CgXvaIncrementalSimdAadReport {
                incremental: CgXvaIncrementalValuation::from_pair(pr.valuation.clone(), comb_val),
                delta_cva_gradients: cva,
                delta_total_xva_gradients: tot,
                delta_t0_mtm_gradients: t0,
                par_quote_sensitivities: None,
                par_swaption_vegas: None,
                diagnostics: diag,
                deal_trade_count: deal.len(),
                base_trade_count: self.base_trade_count,
            };
            rep.attach_pullbacks(&self.market, &self.extensions, pb)?;
            Ok(rep)
        })
    }
}

// KKT-IFT Portfolio Compression Optimizer (`ql_ad::BoxEqualityQpSpec`)

/// Quadratic XVA + IM + transaction-cost portfolio compression problem subject to
/// equality neutrality constraints $E \Delta w = d$ and notional bounds $\ell_i \le \Delta w_i \le u_i$.
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaCompressionKktSpec<T: Real = f64> {
    pub baseline_xva: T,
    pub initial_weights: Vec<T>,
    pub xva_gradient: Vec<T>,
    pub xva_hessian: Vec<Vec<T>>,
    pub im_penalty_weight: T,
    pub im_covariance: Vec<Vec<T>>,
    pub transaction_costs: Vec<T>,
    pub neutrality_matrix: Vec<Vec<T>>,
    pub neutrality_rhs: Vec<T>,
    pub lower_bounds: Vec<Option<T>>,
    pub upper_bounds: Vec<Option<T>>,
}

/// Optimal KKT-IFT compression adjustments, multipliers, objective reduction, and active-set diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaCompressionKktReport<T: Real = f64> {
    pub notional_adjustments: Vec<T>,
    pub post_compression_weights: Vec<T>,
    pub eq_multipliers: Vec<T>,
    pub box_multipliers: Vec<T>,
    pub baseline_objective: T,
    pub optimized_objective: T,
    pub objective_reduction: T,
    pub max_equality_residual: f64,
    pub kkt_max_error: f64,
    pub active_lower: Vec<bool>,
    pub active_upper: Vec<bool>,
}

/// Computes optimal DV01/FX-neutral trade notional adjustments minimizing quadratic
/// XVA + IM + transaction cost via [`ql_ad::try_solve_box_equality_qp_ift`] with exact
/// `<T: Real>` (`f64`, `Dual<N>`, `Dual2<N>`, `TapeVar`) KKT-IFT sensitivities.
pub fn try_optimize_cg_xva_compression_kkt<T: Real>(
    spec: &CgXvaCompressionKktSpec<T>,
) -> Result<CgXvaCompressionKktReport<T>, CamAmcCubeError> {
    TapeScope::rollback_on_err(|| {
        let (n, m) = (spec.initial_weights.len(), spec.neutrality_rhs.len());
        let mat_ok = |a: &[Vec<T>], r: usize| a.len() == r && a.iter().all(|row| row.len() == n);
        if n == 0
            || m > n
            || [
                spec.xva_gradient.len(),
                spec.transaction_costs.len(),
                spec.lower_bounds.len(),
                spec.upper_bounds.len(),
            ]
            .iter()
            .any(|&l| l != n)
            || !mat_ok(&spec.xva_hessian, n)
            || !mat_ok(&spec.im_covariance, n)
            || !mat_ok(&spec.neutrality_matrix, m)
        {
            return Err(cfg_err("CgXvaCompressionKktSpec dimensions invalid"));
        }
        let fin_v = |s: &[T]| s.iter().all(|x| x.all_lanes_finite());
        let fin_m = |a: &[Vec<T>]| a.iter().all(|r| fin_v(r));
        let fin_o = |s: &[Option<T>]| s.iter().flatten().all(|x| x.all_lanes_finite());
        let vs = [
            &spec.initial_weights[..],
            &spec.xva_gradient,
            &spec.transaction_costs,
            &spec.neutrality_rhs,
        ];
        let ms = [
            &spec.xva_hessian,
            &spec.im_covariance,
            &spec.neutrality_matrix,
        ];
        if !(fin_v(&[spec.baseline_xva, spec.im_penalty_weight])
            && vs.iter().all(|s| fin_v(s))
            && ms.iter().all(|a| fin_m(a))
            && fin_o(&spec.lower_bounds)
            && fin_o(&spec.upper_bounds))
        {
            return Err(nf_err("CgXvaCompressionKktSpec non-finite input"));
        }
        if spec.im_penalty_weight.val() < 0.0
            || spec.transaction_costs.iter().any(|k| k.val() < 0.0)
        {
            return Err(cfg_err(
                "im_penalty_weight and transaction_costs must be >= 0",
            ));
        }
        let mut h = spec.xva_hessian.clone();
        let mut c = Vec::with_capacity(n);
        let one = ScaledJetCoeff::from_f64(1.);
        let half = one.scale_exp2(-1);
        let penalty = spec.im_penalty_weight;
        // A passive Σw can be formed once when all products and row sums
        // are in range. Otherwise keep λ and both weights through contraction.
        let ordinary = 2f64.powi(-256)..=2f64.powi(256);
        let compact = spec
            .initial_weights
            .iter()
            .chain(spec.im_covariance.iter().flatten())
            .all(|x| {
                !x.has_nonzero_derivative_lanes()
                    && (x.val() == 0. || ordinary.contains(&x.val().abs()))
            });
        let mut base = Vec::with_capacity(if compact { n + 1 } else { n * n + 1 });
        base.push((one, [spec.baseline_xva, T::one(), T::one(), T::one()]));
        let mut terms = Vec::with_capacity(n + 1);
        for i in 0..n {
            terms.clear();
            terms.push((one, [spec.xva_gradient[i], T::one(), T::one()]));
            let mut sw = T::zero();
            for (j, &covariance) in spec.im_covariance[i].iter().enumerate() {
                let w = spec.initial_weights[j];
                h[i][j] += penalty * covariance;
                if compact {
                    sw += covariance * w;
                } else {
                    terms.push((one, [penalty, covariance, w]));
                    base.push((half, [penalty, spec.initial_weights[i], covariance, w]));
                }
            }
            if compact {
                terms.push((one, [penalty, sw, T::one()]));
                base.push((half, [penalty, spec.initial_weights[i], sw, T::one()]));
            }
            h[i][i] += spec.transaction_costs[i];
            c.push(T::sum_products(&terms));
        }
        let base_obj = T::sum_products(&base);
        let qp = BoxEqualityQpSpec {
            hessian: h,
            linear: c,
            eq_mat: spec.neutrality_matrix.clone(),
            eq_rhs: spec.neutrality_rhs.clone(),
            lower: spec.lower_bounds.clone(),
            upper: spec.upper_bounds.clone(),
        };
        let sol = try_solve_box_equality_qp_ift(&qp).map_err(|e| match e {
            KktQpIftError::NonFiniteInput => nf_err(e.to_string()),
            _ => cfg_err(format!("KKT-IFT compression QP failed: {e}")),
        })?;
        let post_w: Vec<_> = spec
            .initial_weights
            .iter()
            .zip(&sol.solution)
            .map(|(&w, &d)| w + d)
            .collect();
        let (opt_obj, red) = (base_obj + sol.objective, -sol.objective);
        let mut max_eq = 0.0_f64;
        let mut residual = Vec::with_capacity(n + 1);
        for (row, rhs) in spec.neutrality_matrix.iter().zip(&spec.neutrality_rhs) {
            residual.clear();
            residual.push((-one, [rhs.val(), 1.]));
            for (a, x) in row.iter().zip(&sol.solution) {
                residual.push((one, [a.val(), x.val()]));
            }
            max_eq = max_eq.max(f64::sum_products(&residual).abs());
        }
        if ![
            &sol.solution[..],
            &post_w,
            &sol.eq_multipliers,
            &sol.box_multipliers,
            &[base_obj, opt_obj, red],
        ]
        .iter()
        .all(|s| fin_v(s))
            || !max_eq.is_finite()
        {
            return Err(nf_err("KKT-IFT compression non-finite output"));
        }
        Ok(CgXvaCompressionKktReport {
            notional_adjustments: sol.solution,
            post_compression_weights: post_w,
            eq_multipliers: sol.eq_multipliers,
            box_multipliers: sol.box_multipliers,
            baseline_objective: base_obj,
            optimized_objective: opt_obj,
            objective_reduction: red,
            max_equality_residual: max_eq,
            kkt_max_error: sol.kkt_max_error,
            active_lower: sol.active_lower,
            active_upper: sol.active_upper,
        })
    })
}

/// Builds a DV01- and FX-neutral [`CgXvaCompressionKktSpec<f64>`] directly from a netting set's
/// Euler trade XVA allocations, exact analytic $t = 0$ parallel DV01 / FX delta rows, and clean-P&L covariance.
#[allow(clippy::too_many_arguments)]
pub fn try_build_cg_xva_compression_spec(
    config: &CgXvaConfig,
    mkt: &CgXvaMarketInputs<f64>,
    ext: &CgXvaMarketExtensions<f64>,
    opt: &CgXvaEnhancedOptions<f64>,
    trades: &[CgXvaTradeSpec],
    times: &[f64],
    im_penalty_weight: f64,
    transaction_costs: Vec<f64>,
    lower_bounds: Vec<Option<f64>>,
    upper_bounds: Vec<Option<f64>>,
) -> Result<CgXvaCompressionKktSpec<f64>, CamAmcCubeError> {
    let n = trades.len();
    if n == 0 {
        return Err(cfg_err("at least one trade required"));
    }
    if !im_penalty_weight.is_finite() || im_penalty_weight < 0.0 {
        return Err(cfg_err("im_penalty_weight must be finite >= 0"));
    }
    if transaction_costs.len() != n
        || lower_bounds.len() != n
        || upper_bounds.len() != n
        || transaction_costs.iter().any(|k| !k.is_finite() || *k < 0.0)
        || lower_bounds.iter().flatten().any(|v| !v.is_finite())
        || upper_bounds.iter().flatten().any(|v| !v.is_finite())
    {
        return Err(cfg_err("compression spec vector lengths or bounds invalid"));
    }
    let pr = eval_primal_bundle(
        config,
        mkt,
        ext,
        opt,
        trades,
        times,
        Evaluation::Compression,
    )?;
    let (ed, mut raw_rows) = (lift_ext_dual::<1>(ext), Vec::new());
    let has_berm = !pr.eval.berm_policies.is_empty();
    let mut push_dual = |md: &CgXvaMarketInputs<Dual<1>>| -> Result<(), CamAmcCubeError> {
        let (cs, ics, cam) = build_curves_and_cam_ext(md, &ed)?;
        let pc = TradeEvalPrecomp::build(&cam, &ics, &ed, trades, times)?;
        let x0 = cam.initial_state();
        let mut row: Vec<f64> = trades
            .iter()
            .enumerate()
            .map(|(i, tr)| {
                eval_trade_at_ext(&cam, &cs, tr, &pc.entries[i], 0, 0.0, &x0, |k, _| {
                    Some(x0[k])
                })
                .d[0]
            })
            .collect();
        if has_berm {
            let g_d =
                CgSimulationGrid::from_sim_grid(config, pr.grid.times.clone(), times, &cam, &cs)?;
            let (st_d, nm_d) = g_d.simulate(&cam, &cs, &cam.initial_state())?;
            for pol in &pr.eval.berm_policies {
                let (bt0, _, _) = eval_frozen_policy_on_states(
                    std::slice::from_ref(pol),
                    &cam,
                    &cs,
                    &g_d.times,
                    times,
                    &g_d.exp_to_sim,
                    config.n_paths,
                    &st_d,
                    &nm_d,
                )?;
                row[pol.trade_idx] = bt0.d[0];
            }
        }
        let mx = row.iter().fold(0.0_f64, |a, &x| a.max(x.abs()));
        if mx > 1e-10 {
            raw_rows.push(row.into_iter().map(|x| x / mx).collect::<Vec<f64>>());
        }
        Ok(())
    };
    for c in 0..mkt.zero_curves.len() {
        let mut md = lift_market_dual::<1>(mkt);
        for r in &mut md.zero_curves[c].zero_rates {
            *r = Dual::variable(r.val, 0);
        }
        push_dual(&md)?;
    }
    for f in 0..mkt.fx_spots.len() {
        let mut md = lift_market_dual::<1>(mkt);
        md.fx_spots[f] = Dual::variable(mkt.fx_spots[f], 0);
        push_dual(&md)?;
    }

    // Orthonormalize homogeneous neutrality rows via 2-pass modified Gram–Schmidt so
    // `neutrality_matrix` always has full row rank `r <= n` and condition number `1.0`.
    let mut eq_mat: Vec<Vec<f64>> = Vec::new();
    for row in raw_rows {
        let norm0 = row.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm0 <= 1e-10 {
            continue;
        }
        let mut v: Vec<f64> = row.into_iter().map(|x| x / norm0).collect();
        for _ in 0..2 {
            for b in &eq_mat {
                let dot: f64 = v.iter().zip(b).map(|(&a, &c)| a * c).sum();
                for (vi, &bi) in v.iter_mut().zip(b) {
                    *vi -= dot * bi;
                }
            }
        }
        let res_norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if res_norm > 1e-8 && eq_mat.len() < n {
            eq_mat.push(v.into_iter().map(|x| x / res_norm).collect());
        }
    }

    let (nt, np, inv_np, ev) = (
        times.len(),
        config.n_paths,
        1.0 / config.n_paths as f64,
        &pr.eval,
    );
    let mpor_w = if config.mpor_years > 0.0 {
        config.mpor_years
    } else {
        1.0
    };
    let (mut cov_mat, mut prev) = (vec![vec![0.0; n]; n], 0.0_f64);
    for (m, &t_m) in times.iter().enumerate() {
        let dt = t_m - prev;
        prev = t_m;
        if dt <= 0.0 {
            continue;
        }
        let dvi: Vec<Vec<f64>> = (0..n)
            .map(|ti| {
                let row: Vec<f64> = (0..np)
                    .map(|p| {
                        let vp = if m == 0 {
                            ev.t0_per_trade[ti]
                        } else {
                            ev.v_tr[(ti * nt + m - 1) * np + p]
                        };
                        clean_pnl(
                            ev.v_tr[(ti * nt + m) * np + p],
                            ev.cf_tr[(ti * nt + m) * np + p],
                            vp,
                        )
                    })
                    .collect();
                let mu = row.iter().sum::<f64>() * inv_np;
                row.into_iter().map(|d| d - mu).collect()
            })
            .collect();
        for i in 0..n {
            for j in i..n {
                let c = dvi[i]
                    .iter()
                    .zip(&dvi[j])
                    .map(|(&a, &b)| a * b)
                    .sum::<f64>()
                    * inv_np
                    * mpor_w;
                cov_mat[i][j] += c;
                if j != i {
                    cov_mat[j][i] += c;
                }
            }
        }
    }
    Ok(CgXvaCompressionKktSpec {
        baseline_xva: pr.valuation.total_xva,
        initial_weights: vec![1.0; n],
        xva_gradient: map_v(&pr.valuation.trade_allocations, |a| a.total_xva),
        xva_hessian: vec![vec![0.0; n]; n],
        im_penalty_weight,
        im_covariance: cov_mat,
        transaction_costs,
        neutrality_rhs: vec![0.0; eq_mat.len()],
        neutrality_matrix: eq_mat,
        lower_bounds,
        upper_bounds,
    })
}
