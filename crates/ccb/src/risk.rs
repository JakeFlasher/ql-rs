use crate::afv::{
    AfvPdeConfig, CoupledClausePdeConfig, CoupledClausePdeResult, CtmcConfig, HestonCbConfig,
    TwoFactorCbConfig, price_afv_pde, price_coupled_clause_afv_pde, price_ctmc_cb,
    price_heston_cb_only, price_two_factor_cb_only,
};
use crate::analytics::{
    ParityReport, ThreeLineZone, accrued_interest_per_100, bond_yield_analytics_with_tax,
    parity_report, three_line_safety_report,
};
use crate::calendar::ChinaExchangeCalendar;
use crate::contract::{ConvertibleBondSpec, CorporateAction, ValidatedConvertibleBondSpec};
use crate::diagnostics::{DiagnosticsRequest, ModelDiagnostics};
use crate::errors::{CbMarketError, CbPricingError};
use crate::events::EventKind;
use crate::hybrid_amc::{HwHazardCbModel, price_hybrid_amc_cb, price_lsmc_cb_with_slv};
use crate::lattice::{TfLatticeConfig, WillowTreeConfig, price_tf_lattice, price_willow_tree_cb};
use crate::lsmc::{LsmcConfig, price_lsmc_cb};
use crate::market::{ConvertibleMarketSnapshot, CurveSnapshot, EquityVolSnapshot};
use crate::resolve::{ResolvedConvertibleBond, ResolvedEventGrid, resolve_contract};
use crate::state::EventStateKey;
use ql_ad::{Dual, Dual2, Real};
use ql_credit::SurvivalProbabilityCurve;
use ql_curves::DiscountCurve;
use ql_math::brent_solve;
use ql_models::{CalibratedSlvModel, HestonParams, SlvLeverageSlice};
use ql_time::{BusinessDayConvention, Date, DayCounter};
use ql_vol::black_scholes_price;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};

/// Constant-leverage Heston-SLV family. The volatility anchor is frozen across
/// risk bumps and calibration; arbitrary leverage tables use the SLV adapters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SlvLsmcCbConfig {
    pub v0: f64,
    pub kappa: f64,
    pub theta: f64,
    pub sigma_v: f64,
    pub rho: f64,
    pub mixing_fraction: f64,
    pub leverage_scale: f64,
    pub reference_volatility: f64,
    pub lsmc: LsmcConfig,
}

impl SlvLsmcCbConfig {
    pub fn validate(&self) -> Result<(), CbPricingError> {
        if [self.v0, self.kappa, self.theta, self.sigma_v]
            .iter()
            .any(|v| !v.is_finite() || *v < 0.0)
            || !self.rho.is_finite()
            || !(-1.0..=1.0).contains(&self.rho)
            || !self.mixing_fraction.is_finite()
            || !(0.0..=1.0).contains(&self.mixing_fraction)
            || !self.leverage_scale.is_finite()
            || self.leverage_scale <= 0.0
            || !self.reference_volatility.is_finite()
            || self.reference_volatility <= 0.0
        {
            return Err(CbPricingError::InvalidRequest(
                "invalid compact SLV parameters or volatility anchor".into(),
            ));
        }
        Ok(())
    }

    fn calibrated(&self) -> Result<CalibratedSlvModel<f64>, CbPricingError> {
        self.validate()?;
        Ok(CalibratedSlvModel {
            heston: HestonParams {
                v0: self.v0,
                kappa: self.kappa,
                theta: self.theta,
                sigma_v: self.sigma_v,
                rho: self.rho,
            },
            mixing_fraction: self.mixing_fraction,
            slices: vec![SlvLeverageSlice {
                time: 0.0,
                log_moneyness_grid: vec![0.0],
                leverage: vec![self.leverage_scale],
            }],
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum CbModel {
    TfLattice(TfLatticeConfig),
    AfvPde(AfvPdeConfig),
    Lsmc(LsmcConfig),
    WillowTree(WillowTreeConfig),
    Ctmc(CtmcConfig),
    TwoFactor(TwoFactorCbConfig),
    Heston(HestonCbConfig),
    CoupledClauseAfv(CoupledClausePdeConfig),
    HwHazardAmc {
        model: HwHazardCbModel,
        lsmc: LsmcConfig,
    },
    SlvLsmc(SlvLsmcCbConfig),
}

impl Default for CbModel {
    fn default() -> Self {
        Self::TfLattice(TfLatticeConfig::default())
    }
}

/// Engine selector used by workstation adapters.  It is an alias rather than
/// a second configuration enum, so pricing and presentation always share the
/// exact same backend settings.
pub type CbEngineKind = CbModel;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CbScenarioPerturbation {
    pub spot_multiplier: f64,
    pub vol_shift: f64,
    pub rate_shift: f64,
    pub credit_spread_shift: f64,
}

/// Frozen training-family inputs. Only the four declared scalar directions may vary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CbSurrogateFrozenInputs {
    pub spec: crate::contract::ConvertibleBondSpec,
    pub market: ConvertibleMarketSnapshot,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CbFeatureRecord {
    #[serde(default)]
    pub frozen_inputs: Option<Box<CbSurrogateFrozenInputs>>,
    pub spot: f64,
    pub moneyness: f64,
    pub flat_volatility: f64,
    pub zero_rate_1y: f64,
    pub hazard_rate_1y: f64,
    pub remaining_maturity_years: f64,
    pub conversion_ratio: f64,
    pub accrued_per_100: f64,
    pub remaining_coupon_count: usize,
    pub call_active: bool,
    pub put_active: bool,
    pub reset_active: bool,
    pub event_state_version: String,
    #[serde(default)]
    pub event_state_key: Option<EventStateKey>,
    pub trusted_model_price: f64,
    pub trusted_bond_floor: f64,
    pub trusted_equity_value: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CbSurrogateDataset {
    pub event_state_version: String,
    #[serde(default)]
    pub event_state_key: Option<EventStateKey>,
    pub spot_bounds: (f64, f64),
    pub vol_bounds: (f64, f64),
    pub rate_bounds: (f64, f64),
    pub credit_bounds: (f64, f64),
    pub records: Vec<CbFeatureRecord>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CbChebyshevSurrogate {
    #[serde(default)]
    pub frozen_inputs: Option<Box<CbSurrogateFrozenInputs>>,
    pub model_version: String,
    pub event_state_version: String,
    #[serde(default)]
    pub event_state_key: Option<EventStateKey>,
    pub max_degree: usize,
    pub spot_bounds: (f64, f64),
    pub vol_bounds: (f64, f64),
    pub rate_bounds: (f64, f64),
    pub credit_bounds: (f64, f64),
    pub multi_indices: Vec<[usize; 4]>,
    pub price_coefficients: Vec<f64>,
    pub bond_floor_coefficients: Vec<f64>,
    pub in_sample_rmse: f64,
    pub held_out_max_abs_error: f64,
    /// Empirical sample error only; not a mathematical domain or Greek bound.
    pub certified_error_envelope: f64,
    pub max_allowed_envelope: f64,
    pub fallback_model: CbModel,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CbSurrogateValuationReport {
    pub model_price: f64,
    pub bond_floor: f64,
    pub equity_value: f64,
    pub delta: f64,
    pub gamma: f64,
    pub vega: f64,
    pub rho: f64,
    pub cs01: f64,
    pub certified_error_envelope: f64,
    pub in_training_domain: bool,
    pub fallback_triggered: bool,
    pub extrapolation_warning: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelCapability {
    Exact,
    Approximate,
    Unsupported,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RiskRequest {
    pub include_greeks: bool,
    pub spot_bump: f64,
    pub vol_bump: f64,
    pub rate_bump: f64,
    pub credit_bump: f64,
    pub theta_days: f64,
}

impl Default for RiskRequest {
    fn default() -> Self {
        Self {
            include_greeks: true,
            spot_bump: 0.01,
            vol_bump: 0.01,
            rate_bump: 0.0001,
            credit_bump: 0.0001,
            theta_days: 1.0,
        }
    }
}

impl RiskRequest {
    pub(crate) fn validate(&self) -> Result<(), CbPricingError> {
        if !self.spot_bump.is_finite() || self.spot_bump <= 0.0 || self.spot_bump >= 1.0 {
            return Err(CbPricingError::InvalidRequest(
                "spot_bump must be finite and in (0, 1)".into(),
            ));
        }
        for (name, value) in [
            ("vol_bump", self.vol_bump),
            ("rate_bump", self.rate_bump),
            ("credit_bump", self.credit_bump),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(CbPricingError::InvalidRequest(format!(
                    "{name} must be finite and positive"
                )));
            }
        }
        if !self.theta_days.is_finite()
            || self.theta_days <= 0.0
            || self.theta_days > f64::from(i32::MAX)
            || (self.theta_days - self.theta_days.round()).abs() > 1e-12
        {
            return Err(CbPricingError::InvalidRequest(
                "theta_days must be a positive whole number within the date range".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DiagnosticsRequestWithRisk {
    pub diagnostics: DiagnosticsRequest,
    pub risk: RiskRequest,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Greeks {
    pub delta: f64,
    pub gamma: f64,
    pub vega: f64,
    pub theta: f64,
    pub rho: f64,
    /// Derivative per unit hazard, not per basis point.
    pub cs01: f64,
    pub key_rate_dv01: Vec<f64>,
}

impl Greeks {
    /// Price change for a one-basis-point parallel hazard shift.
    pub fn cs01_per_bp(&self) -> f64 {
        self.cs01 * 1e-4
    }
}

impl Default for Greeks {
    fn default() -> Self {
        Self {
            delta: 0.0,
            gamma: 0.0,
            vega: 0.0,
            theta: 0.0,
            rho: 0.0,
            cs01: 0.0,
            key_rate_dv01: Vec::new(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CbPricingRequest {
    pub model: CbModel,
    pub risk: RiskRequest,
    pub diagnostics: DiagnosticsRequest,
    /// Optional observed clean price quoted per 100 par.
    pub clean_price: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BucketedCreditRiskReport {
    pub base_model_price: f64,
    pub pillar_times: Vec<f64>,
    pub key_rate_cs01: Vec<f64>,
    pub sum_key_rate_cs01: f64,
    pub parallel_cs01: f64,
    pub recovery_upsilon: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ThetaDecompositionReport {
    pub base_model_price: f64,
    pub shifted_model_price: f64,
    pub horizon_days: f64,
    pub total_theta_per_day: f64,
    pub total_horizon_pnl: f64,
    pub pure_calendar_decay_pnl: f64,
    pub curve_rolldown_pnl: f64,
    pub discrete_event_crossing_pnl: f64,
    pub crossed_coupon_cash: f64,
    pub crossed_event_count: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CbArbitrageMarketStep {
    pub valuation_date: ql_time::Date,
    pub market: ConvertibleMarketSnapshot,
    pub coupon_cash_per_unit: f64,
    pub stock_dividend_per_share: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CbArbitrageConfig {
    pub notional_units: f64,
    pub funding_rate_annual: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CbArbitrageStepPnl {
    pub date: ql_time::Date,
    pub hedge_shares_per_unit: f64,
    pub cb_price_pnl: f64,
    pub short_equity_pnl: f64,
    pub coupon_carry_pnl: f64,
    pub short_dividend_drag_pnl: f64,
    pub short_borrow_cost_pnl: f64,
    pub funding_cost_pnl: f64,
    pub delta_pnl: f64,
    pub gamma_pnl: f64,
    pub vega_pnl: f64,
    pub rate_dv01_pnl: f64,
    pub credit_omicron_pnl: f64,
    pub theta_pnl: f64,
    pub unexplained_residual_pnl: f64,
    pub total_hedged_pnl: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CbArbitrageBacktestReport {
    pub steps: Vec<CbArbitrageStepPnl>,
    pub cumulative_hedged_pnl: f64,
    pub cumulative_cb_price_pnl: f64,
    pub cumulative_short_equity_pnl: f64,
    pub cumulative_carry_net_pnl: f64,
    pub cumulative_gamma_pnl: f64,
    pub cumulative_vega_pnl: f64,
    pub cumulative_credit_omicron_pnl: f64,
    pub cumulative_theta_pnl: f64,
    pub cumulative_unexplained_pnl: f64,
    pub annualized_pnl_volatility: f64,
}

impl Default for CbPricingRequest {
    fn default() -> Self {
        Self {
            model: CbModel::TfLattice(TfLatticeConfig::default()),
            risk: RiskRequest::default(),
            diagnostics: DiagnosticsRequest::default(),
            clean_price: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConvertibleBondReport {
    pub fair_value: Option<f64>,
    pub model_price: f64,
    pub parity: f64,
    pub premium: f64,
    pub bond_floor: f64,
    pub equity_value: f64,
    pub greeks: Greeks,
    pub diagnostics: ModelDiagnostics,
    pub parity_report: Option<ParityReport>,
    pub capability: ModelCapability,
}

/// Exact, structural identity for a convertible-bond valuation.
///
/// Each input's debug representation becomes a structural token stream, with
/// floating-point tokens represented by canonical IEEE-754 bits. The ordered
/// key retains all fields of the contract, market snapshot and pricing request.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct CbValuationCacheKey {
    structural: String,
}

#[inline]
fn canonical_f64_bits(x: f64) -> u64 {
    if x == 0.0 {
        0
    } else if x.is_nan() {
        0x7ff8_0000_0000_0000
    } else {
        x.to_bits()
    }
}

/// Convert a derived `Debug` representation into a deterministic structural
/// token stream.  Integer tokens remain integers; floating-point tokens are
/// replaced with their exact canonical bit pattern.  This keeps `-0.0` and
/// `+0.0` identical while retaining every finite, infinite, and NaN value.
fn canonical_debug<T: std::fmt::Debug>(value: &T) -> String {
    let text = format!("{value:?}");
    let bytes = text.as_bytes();
    let mut output = String::with_capacity(text.len() + 32);
    let mut index = 0;
    while index < bytes.len() {
        if matches!(bytes[index], b'"' | b'\'') {
            let quote = bytes[index];
            let start = index;
            index += 1;
            while index < bytes.len() {
                let ch = bytes[index];
                index += 1;
                if ch == b'\\' {
                    index = (index + 1).min(bytes.len());
                } else if ch == quote {
                    break;
                }
            }
            output.push_str(&text[start..index]);
            continue;
        }
        let mut end = index;
        while end < bytes.len()
            && !bytes[end].is_ascii_whitespace()
            && !matches!(
                bytes[end],
                b',' | b'(' | b')' | b'[' | b']' | b'{' | b'}' | b':' | b'"' | b'\''
            )
        {
            end += 1;
        }
        if end == index {
            output.push(bytes[index] as char);
            index += 1;
            continue;
        }
        let token = &text[index..end];
        let is_special = matches!(token, "NaN" | "inf" | "-inf" | "INFINITY" | "-INFINITY");
        let is_decimal = token.contains('.') || token.contains('e') || token.contains('E');
        if is_special || is_decimal {
            if let Ok(number) = token.parse::<f64>() {
                output.push_str("f64#");
                output.push_str(&format!("{:016x}", canonical_f64_bits(number)));
            } else {
                output.push_str(token);
            }
        } else {
            output.push_str(token);
        }
        index = end;
    }
    output
}

impl CbValuationCacheKey {
    /// Build an exact structural key from all three valuation inputs.
    pub fn from_inputs(
        contract: &ResolvedConvertibleBond,
        market: &ConvertibleMarketSnapshot,
        request: &CbPricingRequest,
    ) -> Self {
        let structural = format!(
            "contract={};market={};request={}",
            canonical_debug(contract),
            canonical_debug(market),
            canonical_debug(request)
        );
        Self { structural }
    }
}

/// Bounded deterministic valuation cache.  The ordered map provides exact
/// structural lookup and `order` implements FIFO eviction.
#[derive(Clone, Debug)]
pub struct CbValuationCache {
    entries: BTreeMap<CbValuationCacheKey, ConvertibleBondReport>,
    order: VecDeque<CbValuationCacheKey>,
    max_entries: usize,
    hits: usize,
    misses: usize,
}

impl CbValuationCache {
    pub fn new(max_entries: usize) -> Self {
        Self {
            entries: BTreeMap::new(),
            order: VecDeque::new(),
            max_entries,
            hits: 0,
            misses: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn hits(&self) -> usize {
        self.hits
    }

    pub fn misses(&self) -> usize {
        self.misses
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
    }

    pub fn price_cb_cached(
        &mut self,
        contract: &ResolvedConvertibleBond,
        market: &ConvertibleMarketSnapshot,
        request: &CbPricingRequest,
    ) -> Result<(ConvertibleBondReport, bool), CbPricingError> {
        let key = CbValuationCacheKey::from_inputs(contract, market, request);
        if let Some(report) = self.entries.get(&key) {
            self.hits += 1;
            return Ok((report.clone(), true));
        }
        let report = try_price_cb(contract, market, request)?;
        self.misses += 1;
        if self.max_entries > 0 {
            while self.entries.len() >= self.max_entries {
                let Some(oldest) = self.order.pop_front() else {
                    break;
                };
                self.entries.remove(&oldest);
            }
            self.entries.insert(key.clone(), report.clone());
            self.order.push_back(key);
        }
        Ok((report, false))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CbClauseAttributionReport {
    pub risk_free_straight_bond: f64,
    pub credit_default_drag: f64,
    pub credit_risky_bond_floor: f64,
    pub voluntary_conversion_value: f64,
    pub holder_put_value: f64,
    pub issuer_call_drag: f64,
    pub downward_reset_value: f64,
    pub total_model_price: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExtendedCbGreeks {
    pub base: Greeks,
    pub parity_delta: f64,
    pub credit_adjusted_delta: f64,
    pub omicron_credit: f64,
    pub upsilon_recovery: f64,
    pub phi_dividend_borrow: f64,
    pub chi_conversion_price: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbXvaCounterpartySpec {
    pub counterparty_hazard_rate: f64,
    pub counterparty_lgd: f64,
    pub own_hazard_rate: f64,
    pub own_lgd: f64,
    pub funding_spread: f64,
    pub collateral_threshold: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbXvaExposureStep {
    pub step_index: usize,
    pub time_years: f64,
    pub expected_mark_to_market: f64,
    pub expected_positive_exposure: f64,
    pub expected_negative_exposure: f64,
    pub potential_future_exposure_95: f64,
    pub discount_factor: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CbXvaExposureReport {
    pub base_clean_price: f64,
    pub base_dirty_price: f64,
    pub asset_swap_strike_par: f64,
    pub cva: f64,
    pub dva: f64,
    pub fva: f64,
    pub bilateral_xva_total: f64,
    pub peak_epe: f64,
    pub peak_pfe_95: f64,
    pub time_weighted_epe: f64,
    pub profile: Vec<CbXvaExposureStep>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CbClauseDominantDriver {
    StraightBond,
    Credit,
    Conversion,
    HolderPut,
    IssuerCall,
    DownwardReset,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CbWorkstationTileSummary {
    pub bond_id: String,
    pub clean_price: f64,
    pub dirty_price: f64,
    pub parity: f64,
    pub bond_floor: f64,
    pub conversion_premium_pct: f64,
    pub pure_bond_premium_pct: f64,
    pub double_low_score: f64,
    pub three_line_zone: ThreeLineZone,
    pub dominant_clause: CbClauseDominantDriver,
    pub delta: f64,
    pub gamma: f64,
    pub vega: f64,
    pub theta_1d: f64,
    pub cs01: f64,
    pub cva_charge: f64,
    pub capability_exact: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CbScenarioCell {
    pub spot_shock_relative: f64,
    pub credit_spread_shock_bps: f64,
    pub shocked_spot: f64,
    pub model_price: f64,
    pub bond_floor: f64,
    pub parity: f64,
    pub unhedged_pnl: f64,
    pub delta_hedged_pnl: f64,
    pub conversion_probability: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CbScenarioMatrixReport {
    pub base_model_price: f64,
    pub base_delta: f64,
    pub spot_shocks_relative: Vec<f64>,
    pub credit_spread_shocks_bps: Vec<f64>,
    pub vol_shock_abs: f64,
    pub cells: Vec<CbScenarioCell>,
    pub worst_unhedged_pnl: f64,
    pub worst_delta_hedged_pnl: f64,
    pub best_delta_hedged_pnl: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConvertibleBreakEvenMetrics {
    pub parity: f64,
    pub conversion_premium_per_100: f64,
    pub conversion_premium_rate: f64,
    pub current_yield_cb: f64,
    pub dividend_yield_stock: f64,
    pub yield_advantage: f64,
    pub dollar_income_advantage_per_100: f64,
    pub simple_break_even_years: Option<f64>,
    pub discounted_break_even_years: Option<f64>,
    pub delta_hedge_shares_per_100: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AscotValuationReport {
    pub model_price: f64,
    pub risk_free_bond_value: f64,
    pub bond_floor: f64,
    pub credit_bond_floor: f64,
    pub credit_discounted_bond_floor: f64,
    pub credit_bond_leg_value: f64,
    pub ascot_option_value: f64,
    pub recall_floor_price: f64,
    pub asset_swap_spread_bps: f64,
    pub implied_leverage: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SmoothAdCbGreeks {
    pub approx_price: f64,
    pub delta: f64,
    pub vega: f64,
    pub rho: f64,
    pub omicron_credit: f64,
    pub upsilon_recovery: f64,
    pub chi_conversion_price: f64,
}

/// Price engines return cash per contract unit while the public analytics
/// quote parity, accrued interest and clean/dirty prices per 100 par.  Keep
/// the conversion at this boundary so every downstream subtraction uses one
/// unit system.
#[inline]
fn cash_to_per_100(contract: &ResolvedConvertibleBond, cash: f64) -> f64 {
    cash * 100.0 / contract.spec.spec.face_per_unit
}

#[inline]
fn per_100_to_cash(contract: &ResolvedConvertibleBond, price: f64) -> f64 {
    price * contract.spec.spec.face_per_unit / 100.0
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LatticeAdCbGreeks {
    pub total_price: f64,
    pub bond_floor: f64,
    pub equity_option_value: f64,
    pub delta: f64,
    pub gamma: f64,
    pub vega: f64,
    pub volga: f64,
    pub rho: f64,
    pub omicron_credit: f64,
    pub upsilon_recovery: f64,
    pub chi_conversion_price: f64,
}

fn price_and_extended_cb_greeks(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    request: &CbPricingRequest,
) -> Result<(ConvertibleBondReport, ExtendedCbGreeks), CbPricingError> {
    request.risk.validate()?;
    let mut base_request = *request;
    base_request.risk.include_greeks = true;
    let base_report = try_price_cb(contract, market, &base_request)?;
    let mut no_risk_request = *request;
    no_risk_request.risk.include_greeks = false;
    no_risk_request.diagnostics.include_convergence = false;
    no_risk_request.diagnostics.include_probabilities = false;
    no_risk_request.diagnostics.include_lattice_summary = false;
    let credit_bump = request.risk.credit_bump.abs().max(1e-8);
    let credit_down = parallel_credit_down_bump(market, credit_bump);
    let up_credit = price_without_risk(
        contract,
        &bump_credit(market, credit_bump),
        &no_risk_request,
    )?;
    let down_credit = price_without_risk(
        contract,
        &bump_credit(market, -credit_down),
        &no_risk_request,
    )?;
    // Credit sensitivity is conventionally reported as the loss in value for
    // a one-unit increase in hazard/spread, hence the non-positive sign even
    // when a backend's raw bump orientation is reversed.
    let omicron_credit = (up_credit - down_credit) / (credit_bump + credit_down);
    let recovery_center = market
        .credit_recovery
        .unwrap_or(contract.spec.spec.default_terms.recovery_rate);
    let recovery_bump = credit_bump.min(0.25);
    let up_recovery = price_without_risk(
        contract,
        &bump_recovery(market, recovery_center, recovery_bump),
        &no_risk_request,
    )?;
    let down_recovery = price_without_risk(
        contract,
        &bump_recovery(market, recovery_center, -recovery_bump),
        &no_risk_request,
    )?;
    let upsilon_recovery =
        (up_recovery - down_recovery) / recovery_bump_span(recovery_center, recovery_bump);
    let borrow_bump = request.risk.rate_bump.abs().max(1e-8);
    let phi_dividend_borrow = {
        let up = price_without_risk(
            contract,
            &bump_borrow(market, borrow_bump),
            &no_risk_request,
        )?;
        let down = price_without_risk(
            contract,
            &bump_borrow(market, -borrow_bump),
            &no_risk_request,
        )?;
        (up - down) / (2.0 * borrow_bump)
    };
    let conversion_bump =
        (contract.state.conversion_price.abs() * request.risk.spot_bump.abs()).max(1e-6);
    let up_conversion = price_without_risk(
        &bump_conversion_price(contract, conversion_bump),
        market,
        &no_risk_request,
    )?;
    let down_conversion = price_without_risk(
        &bump_conversion_price(contract, -conversion_bump),
        market,
        &no_risk_request,
    )?;
    let chi_conversion_price = (up_conversion - down_conversion) / (2.0 * conversion_bump);
    let maturity = contract.event_grid.times.last().copied().unwrap_or(0.0);
    let parity_delta = contract.state.conversion_ratio / contract.spec.spec.face_per_unit * 100.0;
    let credit_adjusted_delta =
        base_report.greeks.delta * market.survival_probability(maturity.max(0.0));
    let extended = ExtendedCbGreeks {
        base: base_report.greeks.clone(),
        parity_delta,
        credit_adjusted_delta,
        omicron_credit,
        upsilon_recovery,
        phi_dividend_borrow,
        chi_conversion_price,
    };
    Ok((base_report, extended))
}

pub fn compute_extended_cb_greeks(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    request: &CbPricingRequest,
) -> Result<ExtendedCbGreeks, CbPricingError> {
    price_and_extended_cb_greeks(contract, market, request).map(|(_, greeks)| greeks)
}

pub fn evaluate_cb_scenario_matrix(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    request: &CbPricingRequest,
    spot_shocks_relative: &[f64],
    credit_spread_shocks_bps: &[f64],
    vol_shock_abs: f64,
) -> Result<CbScenarioMatrixReport, CbPricingError> {
    if spot_shocks_relative.is_empty() || credit_spread_shocks_bps.is_empty() {
        return Err(CbPricingError::InvalidRequest(
            "scenario shock grids must be non-empty".into(),
        ));
    }
    if !vol_shock_abs.is_finite() {
        return Err(CbPricingError::InvalidRequest(
            "volatility shock must be finite".into(),
        ));
    }
    if spot_shocks_relative
        .iter()
        .any(|shock| !shock.is_finite() || *shock <= -1.0)
    {
        return Err(CbPricingError::InvalidRequest(
            "spot shocks must be finite and greater than -100%".into(),
        ));
    }
    if credit_spread_shocks_bps
        .iter()
        .any(|shock| !shock.is_finite())
    {
        return Err(CbPricingError::InvalidRequest(
            "credit spread shocks must be finite".into(),
        ));
    }
    let mut base_request = *request;
    base_request.risk.include_greeks = true;
    let base_report = try_price_cb(contract, market, &base_request)?;
    let base_model_price = base_report.model_price;
    let base_delta = base_report.greeks.delta;
    let mut scenario_request = *request;
    scenario_request.risk.include_greeks = false;
    scenario_request.diagnostics.include_convergence = false;
    scenario_request.diagnostics.include_probabilities = true;
    let mut cells = Vec::with_capacity(spot_shocks_relative.len() * credit_spread_shocks_bps.len());
    for &spot_shock_relative in spot_shocks_relative {
        for &credit_spread_shock_bps in credit_spread_shocks_bps {
            let shocked_spot = market.spot * (1.0 + spot_shock_relative);
            let mut shocked_market = market.with_parallel_vol_shift(vol_shock_abs)?;
            shocked_market.spot = shocked_spot;
            if let Some(surface) = &mut shocked_market.equity_surface {
                surface.spot = shocked_spot;
            }
            let credit_bump = credit_spread_shock_bps * 1e-4;
            shocked_market = bump_credit(&shocked_market, credit_bump);
            if shocked_market.credit_curve.is_none() && credit_bump > 0.0 {
                shocked_market.credit_curve = Some(SurvivalProbabilityCurve::new(
                    shocked_market.valuation_date,
                    vec![1.0],
                    vec![credit_bump],
                ));
            }
            let report = try_price_cb(contract, &shocked_market, &scenario_request)?;
            let unhedged_pnl = report.model_price - base_model_price;
            let delta_hedged_pnl = unhedged_pnl - base_delta * (shocked_spot - market.spot);
            cells.push(CbScenarioCell {
                spot_shock_relative,
                credit_spread_shock_bps,
                shocked_spot,
                model_price: report.model_price,
                bond_floor: report.bond_floor,
                parity: report.parity,
                unhedged_pnl,
                delta_hedged_pnl,
                conversion_probability: report.diagnostics.probabilities.conversion,
            });
        }
    }
    let worst_unhedged_pnl = cells
        .iter()
        .map(|cell| cell.unhedged_pnl)
        .min_by(f64::total_cmp)
        .unwrap_or(0.0);
    let worst_delta_hedged_pnl = cells
        .iter()
        .map(|cell| cell.delta_hedged_pnl)
        .min_by(f64::total_cmp)
        .unwrap_or(0.0);
    let best_delta_hedged_pnl = cells
        .iter()
        .map(|cell| cell.delta_hedged_pnl)
        .max_by(f64::total_cmp)
        .unwrap_or(0.0);
    Ok(CbScenarioMatrixReport {
        base_model_price,
        base_delta,
        spot_shocks_relative: spot_shocks_relative.to_vec(),
        credit_spread_shocks_bps: credit_spread_shocks_bps.to_vec(),
        vol_shock_abs,
        cells,
        worst_unhedged_pnl,
        worst_delta_hedged_pnl,
        best_delta_hedged_pnl,
    })
}

/// Compute finite-difference credit sensitivities by bumping one survival
/// curve hazard pillar at a time, together with the parallel and recovery
/// sensitivities used by the scalar risk report.
pub fn evaluate_bucketed_credit_cs01(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    request: &CbPricingRequest,
) -> Result<BucketedCreditRiskReport, CbPricingError> {
    if market.valuation_date != contract.valuation_date
        || market.venue != contract.spec.spec.venue
        || market.currency != contract.spec.spec.currency
    {
        return Err(CbPricingError::InvalidRequest(
            "market identity must match the resolved contract".into(),
        ));
    }
    request.risk.validate()?;
    let no_risk_request = no_risk_request(request);
    let base_model_price = price_without_risk(contract, market, &no_risk_request)?;
    let bump = request.risk.credit_bump.abs().max(1e-8);
    let (pillar_times, key_rate_cs01, parallel_cs01) =
        if let Some(credit_curve) = market.credit_curve.as_ref() {
            let pillar_times = credit_curve.pillar_times.clone();
            let mut key_rate_cs01 = Vec::with_capacity(credit_curve.hazard_rates.len());
            for (idx, hazard_rate) in credit_curve.hazard_rates.iter().enumerate() {
                let hazard = (*hazard_rate).max(0.0);
                let actual_up = bump;
                let actual_down = bump.min(hazard);
                let up = price_without_risk(
                    contract,
                    &bump_credit_node(market, idx, actual_up),
                    &no_risk_request,
                )?;
                let down = price_without_risk(
                    contract,
                    &bump_credit_node(market, idx, -actual_down),
                    &no_risk_request,
                )?;
                let denominator = (actual_up + actual_down).max(1e-12);
                key_rate_cs01.push((up - down) / denominator * 1e-4);
            }
            let up = price_without_risk(contract, &bump_credit(market, bump), &no_risk_request)?;
            let actual_down = credit_curve
                .hazard_rates
                .iter()
                .copied()
                .map(|rate| bump.min(rate.max(0.0)))
                .fold(bump, f64::min);
            let down = price_without_risk(
                contract,
                &bump_credit(market, -actual_down),
                &no_risk_request,
            )?;
            let parallel_cs01 = (up - down) / (bump + actual_down).max(1e-12) * 1e-4;
            (pillar_times, key_rate_cs01, parallel_cs01)
        } else {
            (
                Vec::new(),
                Vec::new(),
                (price_without_risk(contract, &bump_credit(market, bump), &no_risk_request)?
                    - base_model_price)
                    / bump
                    * 1e-4,
            )
        };
    let recovery_center = market
        .credit_recovery
        .unwrap_or(contract.spec.spec.default_terms.recovery_rate);
    let recovery_bump = bump.min(0.25);
    let up_recovery = price_without_risk(
        contract,
        &bump_recovery(market, recovery_center, recovery_bump),
        &no_risk_request,
    )?;
    let down_recovery = price_without_risk(
        contract,
        &bump_recovery(market, recovery_center, -recovery_bump),
        &no_risk_request,
    )?;
    Ok(BucketedCreditRiskReport {
        base_model_price,
        pillar_times,
        sum_key_rate_cs01: key_rate_cs01.iter().sum(),
        key_rate_cs01,
        parallel_cs01,
        recovery_upsilon: (up_recovery - down_recovery)
            / recovery_bump_span(recovery_center, recovery_bump),
    })
}

/// Decompose a convertible price through a six-leg telescopic clause
/// waterfall: risk-free straight bond, credit drag, voluntary conversion,
/// holder put, issuer call, and downward reset.
pub fn decompose_cb_clause_attribution(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    request: &CbPricingRequest,
) -> Result<CbClauseAttributionReport, CbPricingError> {
    request.risk.validate()?;
    let no_risk = no_risk_request(request);
    clause_attribution_with(contract, market, &|c, m, straight| {
        let model = if straight {
            without_mandatory(no_risk.model)
        } else {
            no_risk.model
        };
        Ok(dispatch_cb_model(c, m, &model, &no_risk.diagnostics)?.0)
    })
}

fn without_mandatory(mut model: CbModel) -> CbModel {
    match &mut model {
        CbModel::TfLattice(c) => c.mandatory_terms = None,
        CbModel::AfvPde(c) => c.mandatory_terms = None,
        CbModel::Lsmc(c) => c.mandatory_terms = None,
        CbModel::WillowTree(c) => c.mandatory_terms = None,
        CbModel::Ctmc(c) => c.mandatory_terms = None,
        CbModel::TwoFactor(c) => c.mandatory_terms = None,
        CbModel::Heston(c) => c.mandatory_terms = None,
        CbModel::HwHazardAmc { lsmc, .. } => lsmc.mandatory_terms = None,
        CbModel::SlvLsmc(c) => c.lsmc.mandatory_terms = None,
        CbModel::CoupledClauseAfv(_) => {}
    }
    model
}

pub(crate) fn clause_attribution_with(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    price: &impl Fn(
        &ResolvedConvertibleBond,
        &ConvertibleMarketSnapshot,
        bool,
    ) -> Result<f64, CbPricingError>,
) -> Result<CbClauseAttributionReport, CbPricingError> {
    if market.valuation_date != contract.valuation_date
        || market.venue != contract.spec.spec.venue
        || market.currency != contract.spec.spec.currency
    {
        return Err(CbPricingError::InvalidRequest(
            "market identity must match the resolved contract".into(),
        ));
    }
    let resolve_variant =
        |spec: ConvertibleBondSpec| {
            let mut r = resolve_contract(
                spec.validate()?,
                &contract.calendar,
                contract.valuation_date,
                None,
            )?;
            r.state = contract.state.clone();
            let retained = contract
                .spec
                .spec
                .issuer_calls
                .iter()
                .filter_map(|c| c.trigger)
                .map(|rule| (rule, !r.spec.spec.issuer_calls.is_empty()))
                .chain(
                    contract
                        .spec
                        .spec
                        .resets
                        .iter()
                        .filter_map(|c| c.trigger)
                        .map(|rule| (rule, !r.spec.spec.resets.is_empty())),
                )
                .chain(
                    contract
                        .spec
                        .spec
                        .holder_puts
                        .iter()
                        .filter_map(|c| c.trigger)
                        .map(|rule| (rule, !r.spec.spec.holder_puts.is_empty())),
                )
                .collect::<Vec<_>>();
            if !r.state.trigger_counters.is_empty() {
                if retained.len() != r.state.trigger_counters.len() {
                    return Err(CbPricingError::InvalidRequest(
                        "incomplete owning trigger histories in attribution".into(),
                    ));
                }
                r.state.trigger_counters = r
                    .state
                    .trigger_counters
                    .into_iter()
                    .zip(retained)
                    .filter_map(|(counter, (_, keep))| keep.then_some(counter))
                    .collect();
            }
            r.state.soft_call_active &= !r.spec.spec.issuer_calls.is_empty();
            r.state.conditional_put_active &= !r.spec.spec.holder_puts.is_empty();
            r.state.reset_active &= !r.spec.spec.resets.is_empty();
            // Historical principal and coupon amounts are authoritative. Event offsets
            // are not: removed clauses change the newly resolved book's indices.
            for event in &mut r.event_book.events {
                if let Some(original) = contract.events_on(event.date).iter().find(|e| {
                    e.source_id == event.source_id && e.kind.label() == event.kind.label()
                }) {
                    *event = original.clone();
                }
            }
            r.coupons = contract.coupons.clone();
            r.payment_dates = contract.payment_dates.clone();
            r.payment_times = contract.payment_times.clone();
            r.coupon_amounts = contract.coupon_amounts.clone();
            r.outstanding_principal = contract.outstanding_principal.clone();
            r.event_grid.times = contract.event_grid.times.clone();
            r.event_grid.dates = contract.event_grid.dates.clone();
            r.event_indices = r
                .event_grid
                .dates
                .iter()
                .map(|&date| crate::resolve::ResolvedEventIndex {
                    date,
                    start: r.event_book.events.partition_point(|e| e.date < date),
                    end: r.event_book.events.partition_point(|e| e.date <= date),
                })
                .collect();
            r.event_grid.indices = r.event_indices.clone();
            r.conversion_available = r
                .event_grid
                .dates
                .iter()
                .map(|&d| r.conversion_is_available(d))
                .collect();
            Ok::<_, CbPricingError>(r)
        };
    let mut straight = contract.spec.spec.clone();
    straight.issuer_calls.clear();
    straight.holder_puts.clear();
    straight.resets.clear();
    straight.make_whole = None;
    straight.conversion.mandatory_conversion_date = None;
    straight.conversion.suspension_windows = vec![crate::contract::ConversionSuspension {
        start_date: straight.conversion.window_start,
        end_date: straight.conversion.window_end,
    }];
    let straight = resolve_variant(straight)?;
    let mut risk_free = market.clone();
    risk_free.credit_curve = None;
    risk_free.credit_recovery = Some(1.0);
    let risk_free_straight_bond = price(&straight, &risk_free, true)?;
    let credit_risky_bond_floor = price(&straight, market, true)?;
    let total_model_price = price(contract, market, false)?;
    let mut terms = contract.spec.spec.clone();
    terms.resets.clear();
    terms.corporate_actions.retain(|action| {
        !matches!(action,
        crate::contract::CorporateAction::DownwardReset { effective_date, .. }
        if *effective_date > contract.valuation_date)
    });
    let call_price = if contract.spec.spec.resets.is_empty()
        && terms.corporate_actions.len() == contract.spec.spec.corporate_actions.len()
    {
        total_model_price
    } else {
        price(&resolve_variant(terms.clone())?, market, false)?
    };
    terms.issuer_calls.clear();
    let put_price = if contract.spec.spec.issuer_calls.is_empty() {
        call_price
    } else {
        price(&resolve_variant(terms.clone())?, market, false)?
    };
    terms.holder_puts.clear();
    let conversion_price = if contract.spec.spec.holder_puts.is_empty() {
        put_price
    } else {
        price(&resolve_variant(terms)?, market, false)?
    };
    Ok(CbClauseAttributionReport {
        risk_free_straight_bond,
        credit_default_drag: credit_risky_bond_floor - risk_free_straight_bond,
        credit_risky_bond_floor,
        voluntary_conversion_value: conversion_price - credit_risky_bond_floor,
        holder_put_value: put_price - conversion_price,
        issuer_call_drag: call_price - put_price,
        downward_reset_value: total_model_price - call_price,
        total_model_price,
    })
}

/// Decompose horizon theta into calendar decay, curve roll-down, and the
/// discrete event transforms crossed by the valuation window.
pub fn decompose_cb_theta(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    request: &CbPricingRequest,
) -> Result<ThetaDecompositionReport, CbPricingError> {
    if market.valuation_date != contract.valuation_date
        || market.venue != contract.spec.spec.venue
        || market.currency != contract.spec.spec.currency
    {
        return Err(CbPricingError::InvalidRequest(
            "market identity must match the resolved contract".into(),
        ));
    }
    request.risk.validate()?;
    let horizon_days = request.risk.theta_days;
    let shift_days = horizon_days.round() as i32;
    let shift_years = horizon_days / 365.0;
    let no_risk_request = no_risk_request(request);
    let base_model_price = price_without_risk(contract, market, &no_risk_request)?;

    let mut frozen_shifted_contract =
        shift_contract_with_reference(contract, shift_days, Some(market.effective_spot()), false)?;
    frozen_shifted_contract.state = contract.state.clone();
    let reference_date = market.valuation_date.add_days(shift_days);
    let mut frozen_date_market = market.clone();
    frozen_date_market.valuation_date = reference_date;
    frozen_date_market.discount_curve.reference_date = reference_date;
    if let Some(curve) = frozen_date_market.credit_curve.as_mut() {
        curve.reference_date = reference_date;
    }
    if let Some(surface) = frozen_date_market.equity_surface.as_mut() {
        surface.valuation_date = reference_date;
    }
    frozen_date_market
        .dividends
        .retain(|dividend| dividend.date > reference_date);
    let cal_price = price_without_risk(
        &frozen_shifted_contract,
        &frozen_date_market,
        &no_risk_request,
    )?;
    let pure_calendar_decay_pnl = cal_price - base_model_price;

    let shifted_market = if claims_settled(&frozen_shifted_contract) {
        frozen_date_market.clone()
    } else {
        shift_market(market, shift_days, shift_years)?
    };
    let roll_price =
        price_without_risk(&frozen_shifted_contract, &shifted_market, &no_risk_request)?;
    let curve_rolldown_pnl = roll_price - cal_price;

    let shifted_contract =
        shift_contract_with_reference(contract, shift_days, Some(market.effective_spot()), false)?;
    let shifted_model_price =
        price_without_risk(&shifted_contract, &shifted_market, &no_risk_request)?;
    let discrete_event_crossing_pnl = shifted_model_price - roll_price;
    let mut crossed_event_count = 0usize;
    let mut crossed_coupon_cash = 0.0;
    for event in contract.event_book.events.iter().filter(|event| {
        event.date > contract.valuation_date && event.date <= shifted_contract.valuation_date
    }) {
        crossed_event_count += 1;
        if matches!(event.kind, EventKind::Coupon | EventKind::Redemption) {
            crossed_coupon_cash += event.cash_amount;
        }
    }
    let total_horizon_pnl = shifted_model_price - base_model_price;
    Ok(ThetaDecompositionReport {
        base_model_price,
        shifted_model_price,
        horizon_days,
        total_theta_per_day: total_horizon_pnl / horizon_days,
        total_horizon_pnl,
        pure_calendar_decay_pnl,
        curve_rolldown_pnl,
        discrete_event_crossing_pnl,
        crossed_coupon_cash,
        crossed_event_count,
    })
}

fn validate_xva_spec(spec: &CbXvaCounterpartySpec) -> Result<(), CbPricingError> {
    if !spec.counterparty_hazard_rate.is_finite() || spec.counterparty_hazard_rate < 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "counterparty_hazard_rate must be finite and non-negative".into(),
        ));
    }
    if !spec.own_hazard_rate.is_finite() || spec.own_hazard_rate < 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "own_hazard_rate must be finite and non-negative".into(),
        ));
    }
    if !spec.counterparty_lgd.is_finite() || !(0.0..=1.0).contains(&spec.counterparty_lgd) {
        return Err(CbPricingError::InvalidRequest(
            "counterparty_lgd must be finite and in [0, 1]".into(),
        ));
    }
    if !spec.own_lgd.is_finite() || !(0.0..=1.0).contains(&spec.own_lgd) {
        return Err(CbPricingError::InvalidRequest(
            "own_lgd must be finite and in [0, 1]".into(),
        ));
    }
    if !spec.funding_spread.is_finite() {
        return Err(CbPricingError::InvalidRequest(
            "funding_spread must be finite".into(),
        ));
    }
    if !spec.collateral_threshold.is_finite() || spec.collateral_threshold < 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "collateral_threshold must be finite and non-negative".into(),
        ));
    }
    Ok(())
}

fn adapter_pricing_request(engine: &CbEngineKind) -> CbPricingRequest {
    let mut request = CbPricingRequest {
        model: *engine,
        ..CbPricingRequest::default()
    };
    request.risk.include_greeks = false;
    request.diagnostics.include_event_ledger = false;
    request.diagnostics.include_convergence = false;
    request.diagnostics.include_probabilities = true;
    request.diagnostics.include_lattice_summary = false;
    request
}

fn scenario_normal_weights(count: usize) -> (Vec<f64>, Vec<f64>) {
    let mut z = Vec::with_capacity(count);
    let mut weights = Vec::with_capacity(count);
    let denominator = (count.saturating_sub(1)).max(1) as f64;
    for index in 0..count {
        let value = -3.0 + 6.0 * index as f64 / denominator;
        z.push(value);
        weights.push((-0.5 * value * value).exp());
    }
    let normalizer = weights.iter().sum::<f64>().max(f64::MIN_POSITIVE);
    for weight in &mut weights {
        *weight /= normalizer;
    }
    (z, weights)
}

fn weighted_percentile(values: &[(f64, f64)], percentile: f64) -> f64 {
    let mut ordered = values.to_vec();
    ordered.sort_by(|left, right| left.0.total_cmp(&right.0));
    let mut cumulative = 0.0;
    for (value, weight) in ordered {
        cumulative += weight;
        if cumulative >= percentile {
            return value;
        }
    }
    values.last().map_or(0.0, |(value, _)| *value)
}

/// Build a deterministic exposure fan and integrate bilateral XVA charges.
pub fn evaluate_cb_xva_exposure_profile(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    xva_spec: &CbXvaCounterpartySpec,
    time_grid_steps: usize,
    spot_scenarios: usize,
) -> Result<CbXvaExposureReport, crate::errors::CcbError> {
    if time_grid_steps < 2 {
        return Err(CbPricingError::InvalidRequest(
            "time_grid_steps must be at least 2".into(),
        ));
    }
    if spot_scenarios < 3 {
        return Err(CbPricingError::InvalidRequest(
            "spot_scenarios must be at least 3".into(),
        ));
    }
    if time_grid_steps > 10_000 || spot_scenarios > 10_000 {
        return Err(CbPricingError::ResourceLimit(
            "XVA exposure fan exceeds the deterministic adapter limit".into(),
        ));
    }
    let scenario_count = spot_scenarios
        .checked_add(1)
        .ok_or_else(|| CbPricingError::ResourceLimit("spot scenario fan is too large".into()))?;
    validate_xva_spec(xva_spec)?;
    let request = adapter_pricing_request(&CbModel::TfLattice(TfLatticeConfig {
        enable_extended_clauses: true,
        future_trigger_mode: crate::state::FutureTriggerMode::ImpliedBarrierApproximation,
        include_convergence: false,
        ..TfLatticeConfig::default()
    }));
    let base_dirty_price = price_without_risk(contract, market, &request)?;
    let base_clean_price =
        base_dirty_price - per_100_to_cash(contract, accrued_interest_per_100(contract));
    let par = contract.spec.spec.face_per_unit.max(1e-12);
    let maturity = contract
        .event_grid
        .times
        .last()
        .copied()
        .unwrap_or(1.0)
        .max(1.0 / time_grid_steps as f64);
    let sigma = market
        .equity_surface
        .as_ref()
        .map_or(0.0, |surface| surface.flat_volatility.max(0.0));
    let rate = market.instantaneous_rate(0.0, maturity.min(1.0));
    let borrow = market.borrow_rate(0.5 * maturity).unwrap_or(0.0);
    let (z_values, weights) = scenario_normal_weights(scenario_count);
    let mut profile = Vec::with_capacity(time_grid_steps);
    let mut cva = 0.0;
    let mut dva = 0.0;
    let mut fva = 0.0;
    let mut peak_epe: f64 = 0.0;
    let mut peak_pfe: f64 = 0.0;
    let mut time_weighted_epe = 0.0;
    let mut previous_time = 0.0;
    for step_index in 1..=time_grid_steps {
        let time = maturity * step_index as f64 / time_grid_steps as f64;
        let dt = (time - previous_time).max(0.0);
        previous_time = time;
        let shift_days = (time * 365.0).round() as i32;
        let horizon_contract = shift_contract_with_reference(
            contract,
            shift_days,
            Some(market.effective_spot()),
            false,
        )?;
        let settled = claims_settled(&horizon_contract);
        let horizon_market = shift_market(market, shift_days, shift_days as f64 / 365.0)?;
        let exchange_cash = if settled { 0.0 } else { par };
        let mut scenario_values = Vec::with_capacity(z_values.len());
        for (z, weight) in z_values.iter().copied().zip(weights.iter().copied()) {
            let drift = (rate - borrow - 0.5 * sigma * sigma) * time;
            let scenario_spot = (market.spot * (drift + sigma * time.sqrt() * z).exp()).max(1e-8);
            let mut scenario_market = horizon_market.clone();
            scenario_market.spot = scenario_spot;
            if let Some(surface) = scenario_market.equity_surface.as_mut() {
                surface.spot = scenario_spot;
            }
            let value = if settled {
                0.0
            } else {
                price_without_risk(&horizon_contract, &scenario_market, &request)?
            };
            let positive = (value - exchange_cash - xva_spec.collateral_threshold).max(0.0);
            let negative = (exchange_cash - value - xva_spec.collateral_threshold).max(0.0);
            scenario_values.push((value, positive, negative, weight));
        }
        let expected_mark_to_market = scenario_values
            .iter()
            .map(|(value, _, _, weight)| weight * (value - exchange_cash))
            .sum::<f64>();
        let expected_positive_exposure = scenario_values
            .iter()
            .map(|(_, positive, _, weight)| weight * positive)
            .sum::<f64>();
        let expected_negative_exposure = scenario_values
            .iter()
            .map(|(_, _, negative, weight)| weight * negative)
            .sum::<f64>();
        let percentile_values = scenario_values
            .iter()
            .map(|(_, positive, _, weight)| (*positive, *weight))
            .collect::<Vec<_>>();
        let potential_future_exposure_95 = weighted_percentile(&percentile_values, 0.95);
        let discount_factor = market.discount_factor(time);
        let joint_hazard = xva_spec.counterparty_hazard_rate + xva_spec.own_hazard_rate;
        let joint_default_annuity = if joint_hazard == 0.0 {
            dt
        } else {
            (-joint_hazard * (time - dt)).exp() * -(-joint_hazard * dt).exp_m1() / joint_hazard
        };
        cva += xva_spec.counterparty_lgd
            * expected_positive_exposure
            * xva_spec.counterparty_hazard_rate
            * joint_default_annuity
            * discount_factor;
        dva += xva_spec.own_lgd
            * expected_negative_exposure
            * xva_spec.own_hazard_rate
            * joint_default_annuity
            * discount_factor;
        fva += xva_spec.funding_spread
            * (expected_positive_exposure + expected_negative_exposure)
            * dt
            * discount_factor;
        peak_epe = peak_epe.max(expected_positive_exposure);
        peak_pfe = peak_pfe.max(potential_future_exposure_95);
        time_weighted_epe += expected_positive_exposure * dt;
        profile.push(CbXvaExposureStep {
            step_index,
            time_years: time,
            expected_mark_to_market,
            expected_positive_exposure,
            expected_negative_exposure,
            potential_future_exposure_95,
            discount_factor,
        });
    }
    Ok(CbXvaExposureReport {
        base_clean_price,
        base_dirty_price,
        asset_swap_strike_par: par,
        cva,
        dva,
        fva,
        bilateral_xva_total: cva - dva + fva,
        peak_epe,
        peak_pfe_95: peak_pfe,
        time_weighted_epe,
        profile,
    })
}

fn dominant_clause_from_attribution(
    attribution: &CbClauseAttributionReport,
) -> CbClauseDominantDriver {
    let candidates = [
        (
            attribution.risk_free_straight_bond.abs(),
            CbClauseDominantDriver::StraightBond,
        ),
        (
            attribution.credit_default_drag.abs(),
            CbClauseDominantDriver::Credit,
        ),
        (
            attribution.voluntary_conversion_value.abs(),
            CbClauseDominantDriver::Conversion,
        ),
        (
            attribution.holder_put_value.abs(),
            CbClauseDominantDriver::HolderPut,
        ),
        (
            attribution.issuer_call_drag.abs(),
            CbClauseDominantDriver::IssuerCall,
        ),
        (
            attribution.downward_reset_value.abs(),
            CbClauseDominantDriver::DownwardReset,
        ),
    ];
    candidates
        .into_iter()
        .max_by(|left, right| left.0.total_cmp(&right.0))
        .map_or(CbClauseDominantDriver::StraightBond, |(_, driver)| driver)
}

/// Combine numerical risk, clause attribution, safety-zone and optional XVA
/// data into a provider-neutral workstation tile.
pub fn build_cb_workstation_tile_summary(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    engine: &CbEngineKind,
    xva_spec: Option<&CbXvaCounterpartySpec>,
) -> Result<CbWorkstationTileSummary, crate::errors::CcbError> {
    let mut request = adapter_pricing_request(engine);
    request.risk.include_greeks = true;
    let (base_report, extended) = price_and_extended_cb_greeks(contract, market, &request)?;
    let dirty_price = cash_to_per_100(contract, base_report.model_price);
    let clean_price = dirty_price - accrued_interest_per_100(contract);
    let analytics = bond_yield_analytics_with_tax(
        contract,
        market,
        dirty_price,
        None,
        crate::analytics::CbInvestorTaxRegime::IndividualOrPublicFund20Pct,
    )?;
    let safety = three_line_safety_report(
        contract,
        market,
        dirty_price,
        None,
        crate::analytics::CbInvestorTaxRegime::IndividualOrPublicFund20Pct,
    )?;
    let attribution = decompose_cb_clause_attribution(contract, market, &request)?;
    let theta = decompose_cb_theta(contract, market, &request)?;
    let cva_charge = if let Some(spec) = xva_spec {
        evaluate_cb_xva_exposure_profile(contract, market, spec, 4, 5)?.cva
    } else {
        0.0
    };
    Ok(CbWorkstationTileSummary {
        bond_id: contract.spec.spec.id.as_str().to_string(),
        clean_price,
        dirty_price,
        parity: base_report.parity,
        bond_floor: cash_to_per_100(contract, base_report.bond_floor),
        conversion_premium_pct: if base_report.parity.abs() > 1e-12 {
            clean_price / base_report.parity - 1.0
        } else {
            0.0
        },
        pure_bond_premium_pct: analytics.pure_bond_premium_rate,
        double_low_score: analytics.double_low,
        three_line_zone: safety.zone,
        dominant_clause: dominant_clause_from_attribution(&attribution),
        delta: extended.base.delta,
        gamma: extended.base.gamma,
        vega: extended.base.vega,
        theta_1d: theta.total_theta_per_day,
        cs01: extended.base.cs01,
        cva_charge,
        capability_exact: base_report.capability == ModelCapability::Exact,
    })
}

pub fn simulate_cb_arbitrage_pnl_attribution(
    spec: &ValidatedConvertibleBondSpec,
    calendar: &ChinaExchangeCalendar,
    initial_market: &ConvertibleMarketSnapshot,
    steps: &[CbArbitrageMarketStep],
    request: &CbPricingRequest,
    config: &CbArbitrageConfig,
) -> Result<CbArbitrageBacktestReport, CbPricingError> {
    if !config.notional_units.is_finite() || config.notional_units <= 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "arbitrage notional_units must be finite and positive".into(),
        ));
    }
    if !config.funding_rate_annual.is_finite() {
        return Err(CbPricingError::InvalidRequest(
            "arbitrage funding_rate_annual must be finite".into(),
        ));
    }
    if steps.is_empty() {
        return Err(CbPricingError::InvalidRequest(
            "at least one arbitrage market step is required".into(),
        ));
    }
    let mut pricing_request = *request;
    pricing_request.risk.include_greeks = true;
    let mut prev_date = initial_market.valuation_date;
    let mut prev_market = initial_market.clone();
    if spec
        .spec
        .corporate_actions
        .iter()
        .any(|a| a.date() <= prev_date)
        || spec.spec.issuer_calls.iter().any(|c| c.trigger.is_some())
        || spec.spec.holder_puts.iter().any(|p| p.trigger.is_some())
        || spec.spec.resets.iter().any(|r| r.trigger.is_some())
    {
        return Err(CbPricingError::UnsupportedClause("backtest requires supplied lifecycle history for historical actions or rolling clauses".into()));
    }
    let initial_contract = resolve_contract(spec.clone(), calendar, prev_date, None)?;
    let mut previous_contract = initial_contract.clone();
    let (mut prev_report, mut prev_greeks) =
        price_and_extended_cb_greeks(&initial_contract, &prev_market, &pricing_request)?;
    let mut pnl_steps = Vec::with_capacity(steps.len());
    let mut cumulative_hedged_pnl = 0.0;
    let mut cumulative_cb_price_pnl = 0.0;
    let mut cumulative_short_equity_pnl = 0.0;
    let mut cumulative_carry_net_pnl = 0.0;
    let mut cumulative_gamma_pnl = 0.0;
    let mut cumulative_vega_pnl = 0.0;
    let mut cumulative_credit_omicron_pnl = 0.0;
    let mut cumulative_theta_pnl = 0.0;
    let mut cumulative_unexplained_pnl = 0.0;
    let mut total_days = 0.0;

    for step in steps {
        if step.valuation_date <= prev_date {
            return Err(CbPricingError::InvalidRequest(
                "arbitrage market steps must be strictly increasing".into(),
            ));
        }
        if step.market.valuation_date != step.valuation_date {
            return Err(CbPricingError::InvalidRequest(
                "arbitrage step market date must equal step valuation date".into(),
            ));
        }
        if !step.coupon_cash_per_unit.is_finite() || !step.stock_dividend_per_share.is_finite() {
            return Err(CbPricingError::InvalidRequest(
                "arbitrage carry inputs must be finite".into(),
            ));
        }
        let current_contract = shift_contract_with_reference(
            &previous_contract,
            step.valuation_date - prev_date,
            Some(prev_market.effective_spot()),
            true,
        )?;
        previous_contract = current_contract.clone();
        let (current_report, current_greeks) =
            price_and_extended_cb_greeks(&current_contract, &step.market, &pricing_request)?;
        let dt_days = f64::from(step.valuation_date - prev_date);
        let dt_years = dt_days / 365.0;
        let units = config.notional_units;
        let hedge_shares_per_unit = -prev_greeks.base.delta;
        let d_spot = step.market.spot - prev_market.spot;
        let d_vol = step
            .market
            .equity_surface
            .map_or(0.0, |surface| surface.flat_volatility)
            - prev_market
                .equity_surface
                .map_or(0.0, |surface| surface.flat_volatility);
        let d_rate =
            step.market.instantaneous_rate(0.0, 1.0) - prev_market.instantaneous_rate(0.0, 1.0);
        let d_hazard = step.market.hazard_rate(1.0) - prev_market.hazard_rate(1.0);
        let cb_price_pnl = units * (current_report.model_price - prev_report.model_price);
        let short_equity_pnl = units * hedge_shares_per_unit * d_spot;
        let coupon_carry_pnl = units * step.coupon_cash_per_unit;
        let short_dividend_drag_pnl = units * hedge_shares_per_unit * step.stock_dividend_per_share;
        let borrow_rate = prev_market.borrow_rate(0.5).unwrap_or(0.0);
        let short_borrow_cost_pnl =
            -units * hedge_shares_per_unit.abs() * prev_market.spot * borrow_rate * dt_years;
        let net_cash_outlay_per_unit =
            (prev_report.model_price + hedge_shares_per_unit * prev_market.spot).max(0.0);
        let funding_cost_pnl =
            -units * net_cash_outlay_per_unit * config.funding_rate_annual * dt_years;
        let delta_pnl = units * prev_greeks.base.delta * d_spot;
        let gamma_pnl = units * 0.5 * prev_greeks.base.gamma * d_spot * d_spot;
        let vega_pnl = units * prev_greeks.base.vega * d_vol;
        let rate_dv01_pnl = units * prev_greeks.base.rho * d_rate;
        let credit_omicron_pnl = units * prev_greeks.omicron_credit * d_hazard;
        let theta_pnl = units * prev_greeks.base.theta * dt_days;
        let unexplained_residual_pnl = cb_price_pnl
            - (delta_pnl + gamma_pnl + vega_pnl + rate_dv01_pnl + credit_omicron_pnl + theta_pnl);
        let total_hedged_pnl = cb_price_pnl
            + short_equity_pnl
            + coupon_carry_pnl
            + short_dividend_drag_pnl
            + short_borrow_cost_pnl
            + funding_cost_pnl;
        let pnl = CbArbitrageStepPnl {
            date: step.valuation_date,
            hedge_shares_per_unit,
            cb_price_pnl,
            short_equity_pnl,
            coupon_carry_pnl,
            short_dividend_drag_pnl,
            short_borrow_cost_pnl,
            funding_cost_pnl,
            delta_pnl,
            gamma_pnl,
            vega_pnl,
            rate_dv01_pnl,
            credit_omicron_pnl,
            theta_pnl,
            unexplained_residual_pnl,
            total_hedged_pnl,
        };
        cumulative_hedged_pnl += pnl.total_hedged_pnl;
        cumulative_cb_price_pnl += pnl.cb_price_pnl;
        cumulative_short_equity_pnl += pnl.short_equity_pnl;
        cumulative_carry_net_pnl += pnl.coupon_carry_pnl
            + pnl.short_dividend_drag_pnl
            + pnl.short_borrow_cost_pnl
            + pnl.funding_cost_pnl;
        cumulative_gamma_pnl += pnl.gamma_pnl;
        cumulative_vega_pnl += pnl.vega_pnl;
        cumulative_credit_omicron_pnl += pnl.credit_omicron_pnl;
        cumulative_theta_pnl += pnl.theta_pnl;
        cumulative_unexplained_pnl += pnl.unexplained_residual_pnl;
        total_days += dt_days;
        pnl_steps.push(pnl);
        prev_date = step.valuation_date;
        prev_market = step.market.clone();
        prev_report = current_report;
        prev_greeks = current_greeks;
    }
    let annualized_pnl_volatility = if pnl_steps.len() < 2 || total_days <= 0.0 {
        0.0
    } else {
        let mean = pnl_steps
            .iter()
            .map(|step| step.total_hedged_pnl)
            .sum::<f64>()
            / pnl_steps.len() as f64;
        let variance = pnl_steps
            .iter()
            .map(|step| (step.total_hedged_pnl - mean).powi(2))
            .sum::<f64>()
            / (pnl_steps.len() - 1) as f64;
        (variance.max(0.0) * 365.0 / (total_days / pnl_steps.len() as f64)).sqrt()
    };
    Ok(CbArbitrageBacktestReport {
        steps: pnl_steps,
        cumulative_hedged_pnl,
        cumulative_cb_price_pnl,
        cumulative_short_equity_pnl,
        cumulative_carry_net_pnl,
        cumulative_gamma_pnl,
        cumulative_vega_pnl,
        cumulative_credit_omicron_pnl,
        cumulative_theta_pnl,
        cumulative_unexplained_pnl,
        annualized_pnl_volatility,
    })
}

pub fn convertible_break_even_metrics(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    dirty_cb_price: f64,
    annual_stock_dividend_per_share: f64,
    delta: f64,
) -> Result<ConvertibleBreakEvenMetrics, CbPricingError> {
    if !dirty_cb_price.is_finite()
        || dirty_cb_price <= 0.0
        || !annual_stock_dividend_per_share.is_finite()
        || annual_stock_dividend_per_share < 0.0
        || !delta.is_finite()
        || !contract.spec.spec.face_per_unit.is_finite()
        || contract.spec.spec.face_per_unit <= 0.0
    {
        return Err(CbPricingError::InvalidRequest(
            "break-even inputs must be finite and in domain".into(),
        ));
    }
    let face = contract.spec.spec.face_per_unit.max(1e-12);
    let parity = contract.state.conversion_ratio * market.effective_spot() / face * 100.0;
    let dirty_price_per_100 = cash_to_per_100(contract, dirty_cb_price);
    let conversion_premium_per_100 = dirty_price_per_100 - parity;
    let conversion_premium_rate = if parity > 0.0 {
        conversion_premium_per_100 / parity
    } else {
        0.0
    };
    let annual_coupon_100 = contract
        .event_book
        .events
        .iter()
        .filter(|event| {
            event.date > contract.valuation_date
                && matches!(event.kind, EventKind::Coupon)
                && event.date <= contract.valuation_date.add_days(365)
        })
        .map(|event| event.cash_amount * 100.0 / face)
        .sum::<f64>();
    let current_yield_cb = annual_coupon_100 / dirty_price_per_100;
    let dividend_yield_stock = if market.spot > 0.0 {
        annual_stock_dividend_per_share / market.spot
    } else {
        0.0
    };
    let yield_advantage = current_yield_cb - dividend_yield_stock;
    let stock_income_per_100 =
        contract.state.conversion_ratio * annual_stock_dividend_per_share * 100.0 / face;
    let dollar_income_advantage_per_100 = annual_coupon_100 - stock_income_per_100;
    let simple_break_even_years = if conversion_premium_per_100 <= 0.0 {
        Some(0.0)
    } else if dollar_income_advantage_per_100 > 0.0 {
        Some(conversion_premium_per_100 / dollar_income_advantage_per_100)
    } else {
        None
    };
    let rate = market
        .discount_factor(1.0)
        .max(1e-12)
        .ln()
        .mul_add(-1.0, 0.0);
    let discounted_break_even_years = if conversion_premium_per_100 <= 0.0 {
        Some(0.0)
    } else if dollar_income_advantage_per_100 <= 0.0 {
        None
    } else if rate.abs() < 1e-12 {
        simple_break_even_years
    } else if conversion_premium_per_100 * rate >= dollar_income_advantage_per_100 {
        None
    } else {
        Some(
            -(1.0 - conversion_premium_per_100 * rate / dollar_income_advantage_per_100).ln()
                / rate,
        )
    };
    Ok(ConvertibleBreakEvenMetrics {
        parity,
        conversion_premium_per_100,
        conversion_premium_rate,
        current_yield_cb,
        dividend_yield_stock,
        yield_advantage,
        dollar_income_advantage_per_100,
        simple_break_even_years,
        discounted_break_even_years,
        delta_hedge_shares_per_100: delta * 100.0 / face,
    })
}

pub fn price_convertible_asset_swap(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    request: &CbPricingRequest,
    funding_spread_bps: f64,
) -> Result<AscotValuationReport, CbPricingError> {
    if !funding_spread_bps.is_finite() {
        return Err(CbPricingError::InvalidRequest(
            "funding spread must be finite".into(),
        ));
    }
    let report = try_price_cb(contract, market, request)?;
    let risk_free_bond_value = risk_free_bond_value(contract, market);
    let credit_bond_floor = credit_discounted_bond_floor(contract, market);
    let credit_bond_leg_value = credit_bond_floor;
    let ascot_option_value = (report.model_price - report.bond_floor).max(0.0);
    let recall_floor_price = contract
        .spec
        .spec
        .issuer_calls
        .iter()
        .map(|call| call.price)
        .min_by(f64::total_cmp)
        .unwrap_or(report.bond_floor)
        .max(report.bond_floor);
    let asset_swap_spread_bps = if credit_bond_leg_value > 1e-12 {
        (risk_free_bond_value - credit_bond_leg_value) / credit_bond_leg_value * 10_000.0
            + funding_spread_bps
    } else {
        funding_spread_bps
    };
    Ok(AscotValuationReport {
        model_price: report.model_price,
        risk_free_bond_value,
        bond_floor: report.bond_floor,
        credit_bond_floor,
        credit_discounted_bond_floor: credit_bond_floor,
        credit_bond_leg_value,
        ascot_option_value,
        recall_floor_price,
        asset_swap_spread_bps,
        implied_leverage: report.model_price / ascot_option_value.max(1e-6),
    })
}

fn smooth_max_lattice<T: Real>(a: T, b: T, width: f64) -> T {
    let w = width.max(1e-12);
    let diff = (a - b) / w;
    if diff.val() >= 0.0 {
        a + T::from_f64(w) * (T::one() + (-diff).exp()).ln()
    } else {
        b + T::from_f64(w) * (T::one() + diff.exp()).ln()
    }
}

fn smooth_min_lattice<T: Real>(a: T, b: T, width: f64) -> T {
    -smooth_max_lattice(-a, -b, width)
}

#[allow(clippy::too_many_arguments)]
fn eval_smooth_tf_lattice<T: Real>(
    contract: &ResolvedConvertibleBond,
    spot: T,
    sigma: T,
    rf: T,
    hazard: T,
    recovery: T,
    conv_price: T,
    steps: usize,
    smoothing_width: f64,
    carry_drain: f64,
) -> (T, T) {
    let steps = steps.max(2);
    let maturity = contract.event_grid.times.last().copied().unwrap_or(0.0);
    let dt = maturity / steps as f64;
    let put_active_at_step = (0..steps)
        .map(|step| {
            if step == 0 {
                return false;
            }
            let t_step = step as f64 * dt;
            contract.spec.spec.holder_puts.iter().any(|put| {
                let start =
                    ((put.start_date - contract.valuation_date).max(0) as f64 / 365.0) - 0.5 * dt;
                let end =
                    ((put.end_date - contract.valuation_date).max(0) as f64 / 365.0) + 0.5 * dt;
                t_step >= start && t_step <= end
            })
        })
        .collect::<Vec<_>>();
    let call_active_at_step = (0..steps)
        .map(|step| {
            if step == 0 {
                return false;
            }
            let t_step = step as f64 * dt;
            contract.spec.spec.issuer_calls.iter().any(|call| {
                let start_date = call.hard_protection_until.map_or(call.start_date, |date| {
                    date.add_days(1).max(call.start_date)
                });
                let start =
                    ((start_date - contract.valuation_date).max(0) as f64 / 365.0) - 0.5 * dt;
                let end =
                    ((call.end_date - contract.valuation_date).max(0) as f64 / 365.0) + 0.5 * dt;
                t_step >= start && t_step <= end
            })
        })
        .collect::<Vec<_>>();
    let face_scale = 100.0 / contract.spec.spec.face_per_unit.max(1e-12);
    let mut step_cash = vec![0.0; steps + 1];
    let mut step_common = vec![0.0; steps + 1];
    for event in &contract.event_book.events {
        if event.date <= contract.valuation_date
            || !matches!(event.kind, EventKind::Coupon | EventKind::Redemption)
        {
            continue;
        }
        let t_event = contract
            .event_grid
            .dates
            .iter()
            .zip(contract.event_grid.times.iter())
            .find(|(date, _)| **date == event.date)
            .map(|(_, time)| *time)
            .unwrap_or_else(|| (event.date - contract.valuation_date) as f64 / 365.0);
        let step = (t_event / dt).round().clamp(1.0, steps as f64) as usize;
        step_cash[step] += event.cash_amount * face_scale;
        if crate::resolve::is_common_due_cash(contract, event) {
            step_common[step] += event.cash_amount * face_scale;
        }
    }

    let call_price_100 = contract
        .spec
        .spec
        .issuer_calls
        .iter()
        .map(|call| call.price * face_scale)
        .filter(|price| price.is_finite())
        .min_by(f64::total_cmp);
    let call_trigger_ratio = contract
        .spec
        .spec
        .issuer_calls
        .iter()
        .filter_map(|call| call.trigger.map(|trigger| trigger.threshold))
        .find(|ratio| ratio.is_finite() && *ratio > 0.0);
    let put_price_100 = contract
        .spec
        .spec
        .holder_puts
        .iter()
        .map(|put| put.price * face_scale)
        .filter(|price| price.is_finite())
        .max_by(f64::total_cmp);
    let put_trigger_ratio = contract
        .spec
        .spec
        .holder_puts
        .iter()
        .filter_map(|put| put.trigger.map(|trigger| trigger.threshold))
        .find(|ratio| ratio.is_finite() && *ratio > 0.0);
    let reset_trigger_ratio = contract
        .spec
        .spec
        .resets
        .iter()
        .filter_map(|reset| reset.trigger.map(|trigger| trigger.threshold))
        .find(|ratio| ratio.is_finite() && *ratio > 0.0);
    let reset_floor_price = contract
        .spec
        .spec
        .resets
        .iter()
        .map(|reset| reset.lower_bound)
        .find(|price| price.is_finite() && *price > 0.0);

    let sigma_floor = sigma.max_val(T::from_f64(1e-8));
    let u = (sigma_floor * dt.sqrt()).exp();
    let d = T::one() / u;
    let growth = ((rf - T::from_f64(carry_drain)) * dt).exp();
    let p = ((growth - d) / (u - d))
        .max_val(T::zero())
        .min_val(T::one());
    let df_rf = (-rf * dt).exp();
    let df_credit = (-(rf + hazard * (T::one() - recovery)) * dt).exp();
    let conversion_face =
        T::from_f64(contract.state.conversion_ratio * contract.state.conversion_price * face_scale);
    let base_ratio = conversion_face / conv_price.max_val(T::from_f64(1e-12));

    let conversion_value = |node_spot: T| {
        let effective_ratio = if let (Some(trigger_ratio), Some(floor_price)) =
            (reset_trigger_ratio, reset_floor_price)
        {
            let reset_weight = (T::from_f64(trigger_ratio) * conv_price - node_spot)
                .smooth_heaviside(T::zero(), smoothing_width);
            let reset_ratio = smooth_max_lattice(
                conversion_face / node_spot.max_val(T::from_f64(floor_price.max(1e-12))),
                base_ratio,
                smoothing_width,
            );
            base_ratio + reset_weight * reset_ratio - reset_weight * base_ratio
        } else {
            base_ratio
        };
        effective_ratio * node_spot
    };
    let node_spot =
        |step: usize, index: usize| spot * u.powf((step - index) as f64) * d.powf(index as f64);

    let terminal_cash = T::from_f64(step_cash[steps] - step_common[steps]);
    let terminal_common = T::from_f64(step_common[steps]);
    let mut values = vec![T::zero(); steps + 1];
    let mut debt = vec![T::zero(); steps + 1];
    for index in 0..=steps {
        let conversion = if contract.conversion_is_available(contract.spec.spec.maturity_date) {
            conversion_value(node_spot(steps, index))
        } else {
            T::from_f64(-1e100)
        };
        values[index] =
            smooth_max_lattice(terminal_cash, conversion, smoothing_width) + terminal_common;
        let conversion_weight =
            (conversion - terminal_cash).smooth_heaviside(T::zero(), smoothing_width);
        debt[index] = (T::one() - conversion_weight) * terminal_cash + terminal_common;
    }

    for step in (0..steps).rev() {
        for index in 0..=step {
            let expected_value = p * values[index] + (T::one() - p) * values[index + 1];
            let expected_debt = p * debt[index] + (T::one() - p) * debt[index + 1];
            let debt_cont = df_credit * expected_debt;
            let value_cont = df_rf * (expected_value - expected_debt) + debt_cont;
            let node = node_spot(step, index);
            let mut adjusted_value = value_cont;
            let mut adjusted_debt = debt_cont;

            if put_active_at_step[step]
                && let Some(put_price) = put_price_100
            {
                let put_level = T::from_f64(put_price);
                let put_value = smooth_max_lattice(adjusted_value, put_level, smoothing_width);
                let put_trig = put_trigger_ratio.map_or(T::one(), |ratio| {
                    (T::from_f64(ratio) * conv_price - node)
                        .smooth_heaviside(T::zero(), smoothing_width)
                });
                let put_itm =
                    (put_level - adjusted_value).smooth_heaviside(T::zero(), smoothing_width);
                let put_ex = put_trig * put_itm;
                adjusted_value += put_trig * (put_value - adjusted_value);
                adjusted_debt += put_ex * (put_level - adjusted_debt);
            }
            if call_active_at_step[step]
                && let Some(call_price) = call_price_100
            {
                let call_level = T::from_f64(call_price);
                let call_value = smooth_min_lattice(adjusted_value, call_level, smoothing_width);
                let call_trig = call_trigger_ratio.map_or(T::one(), |ratio| {
                    (node - T::from_f64(ratio) * conv_price)
                        .smooth_heaviside(T::zero(), smoothing_width)
                });
                let call_itm =
                    (adjusted_value - call_level).smooth_heaviside(T::zero(), smoothing_width);
                let call_ex = call_trig * call_itm;
                let debt_called = smooth_min_lattice(adjusted_debt, call_level, smoothing_width);
                adjusted_value += call_trig * (call_value - adjusted_value);
                adjusted_debt += call_ex * (debt_called - adjusted_debt);
            }

            if step > 0 {
                let cash = T::from_f64(step_cash[step] - step_common[step]);
                adjusted_value += cash;
                adjusted_debt += cash;
            }
            let eligible = crate::afv::conversion_eligibility_date(
                contract,
                maturity * step as f64 / steps as f64,
            );
            let conversion = if contract.conversion_is_available(eligible) {
                conversion_value(node)
            } else {
                T::from_f64(-1e100)
            };
            let conversion_weight =
                (conversion - adjusted_value).smooth_heaviside(T::zero(), smoothing_width);
            let common = T::from_f64(step_common[step]);
            values[index] =
                smooth_max_lattice(adjusted_value, conversion, smoothing_width) + common;
            debt[index] = (T::one() - conversion_weight) * adjusted_debt + common;
        }
    }
    (values[0], debt[0])
}

pub fn lattice_ad_cb_greeks(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    steps: usize,
    smoothing_width: f64,
) -> Result<LatticeAdCbGreeks, CbPricingError> {
    crate::pide::require_immediate_conversion(contract)?;
    market.validate_for_pricing()?;
    let spec = &contract.spec.spec;
    if spec.default_terms.default_date.is_some()
        || spec.conversion.mandatory_conversion_date.is_some()
        || !spec.resets.is_empty()
        || !spec.corporate_actions.is_empty()
        || !market.dividends.is_empty()
        || spec.make_whole.is_some()
        || spec.credit_support.secured
        || spec.credit_support.guarantor.is_some()
        || spec.issuer_calls.iter().any(|x| {
            x.start_date <= contract.valuation_date && x.end_date >= contract.valuation_date
                || x.end_date >= spec.maturity_date
        })
        || spec.holder_puts.iter().any(|x| {
            x.start_date <= contract.valuation_date && x.end_date >= contract.valuation_date
                || x.end_date >= spec.maturity_date
        })
        || spec.issuer_calls.len() > 1
        || spec.holder_puts.len() > 1
        || spec.issuer_calls.iter().any(|x| {
            x.trigger.is_some() || x.notice_days > 0 || x.clean_price || !x.call_waivers.is_empty()
        })
        || spec
            .holder_puts
            .iter()
            .any(|x| x.trigger.is_some() || x.notice_days > 0 || x.clean_price)
        || spec.conversion.accrued_interest
        || spec.conversion_settlement.accrued_interest_on_conversion
        || spec.default_terms.accrued_coupon
        || spec.default_terms.equity_loss != 1.0
        || !spec.default_terms.policy.deterministic_supported()
        || contract.event_book.events.iter().any(|e| {
            !matches!(
                e.kind,
                EventKind::Coupon
                    | EventKind::Redemption
                    | EventKind::IssuerCall { .. }
                    | EventKind::HolderPut { .. }
            )
        })
    {
        return Err(CbPricingError::UnsupportedClause(
            "legacy lattice AD requires plain fixed-strike, immediate untriggered rights without actions, notices or dated default".into()));
    }

    if steps < 2 {
        return Err(CbPricingError::InvalidRequest(
            "lattice steps must be at least two".into(),
        ));
    }
    if !smoothing_width.is_finite() || smoothing_width <= 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "smoothing width must be finite and positive".into(),
        ));
    }
    let maturity = contract.event_grid.times.last().copied().unwrap_or(0.0);
    if !maturity.is_finite() || maturity <= 0.0 {
        return Err(CbPricingError::Solver("non-positive maturity".into()));
    }
    let spot_0 = market.effective_spot();
    let base_vol = market
        .equity_surface
        .as_ref()
        .map_or(0.0, |surface| surface.flat_volatility);
    let sigma_0 = market.effective_volatility(base_vol);
    let rf_0 = -market.discount_factor(maturity).max(1e-12).ln() / maturity;
    let carry_drain = market.effective_carry_drain(rf_0, base_vol);
    let hazard_0 = market.hazard_rate(maturity * 0.5).max(0.0);
    let recovery_0 = market
        .credit_recovery
        .unwrap_or(contract.spec.spec.default_terms.recovery_rate)
        .clamp(0.0, 1.0);
    let conv_price_0 = contract.state.conversion_price.max(1e-12);
    if ![
        spot_0,
        base_vol,
        sigma_0,
        rf_0,
        carry_drain,
        hazard_0,
        recovery_0,
        conv_price_0,
    ]
    .iter()
    .all(|value| value.is_finite())
        || spot_0 <= 0.0
        || base_vol < 0.0
        || sigma_0 < 0.0
    {
        return Err(CbPricingError::InvalidRequest(
            "lattice market inputs are outside their finite domain".into(),
        ));
    }

    type D = Dual<6>;
    let (price, floor) = eval_smooth_tf_lattice(
        contract,
        D::variable(spot_0, 0),
        D::variable(sigma_0, 1),
        D::variable(rf_0, 2),
        D::variable(hazard_0, 3),
        D::variable(recovery_0, 4),
        D::variable(conv_price_0, 5),
        steps,
        smoothing_width,
        carry_drain,
    );
    let spot_second = eval_smooth_tf_lattice(
        contract,
        Dual2::<1>::variable(spot_0, 0),
        Dual2::<1>::from_f64(sigma_0),
        Dual2::<1>::from_f64(rf_0),
        Dual2::<1>::from_f64(hazard_0),
        Dual2::<1>::from_f64(recovery_0),
        Dual2::<1>::from_f64(conv_price_0),
        steps,
        smoothing_width,
        carry_drain,
    );
    let sigma_second = eval_smooth_tf_lattice(
        contract,
        Dual2::<1>::from_f64(spot_0),
        Dual2::<1>::variable(sigma_0, 0),
        Dual2::<1>::from_f64(rf_0),
        Dual2::<1>::from_f64(hazard_0),
        Dual2::<1>::from_f64(recovery_0),
        Dual2::<1>::from_f64(conv_price_0),
        steps,
        smoothing_width,
        carry_drain,
    );
    let result = LatticeAdCbGreeks {
        total_price: price.val,
        bond_floor: floor.val,
        equity_option_value: (price.val - floor.val).max(0.0),
        delta: price.d[0],
        gamma: spot_second.0.d2[0][0],
        vega: price.d[1],
        volga: sigma_second.0.d2[0][0],
        rho: price.d[2],
        omicron_credit: price.d[3],
        upsilon_recovery: price.d[4],
        chi_conversion_price: price.d[5],
    };
    if [
        result.total_price,
        result.bond_floor,
        result.equity_option_value,
        result.delta,
        result.gamma,
        result.vega,
        result.volga,
        result.rho,
        result.omicron_credit,
        result.upsilon_recovery,
        result.chi_conversion_price,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        Ok(result)
    } else {
        Err(CbPricingError::NonFiniteResult)
    }
}

pub fn smooth_ad_cb_greeks(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    smoothing_width: f64,
) -> Result<SmoothAdCbGreeks, CbPricingError> {
    crate::pide::require_immediate_conversion(contract)?;
    market.validate_for_pricing()?;
    if !smoothing_width.is_finite() || smoothing_width <= 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "smoothing width must be finite and positive".into(),
        ));
    }
    let maturity = contract.event_grid.times.last().copied().unwrap_or(0.0);
    if !maturity.is_finite() || maturity <= 0.0 {
        return Err(CbPricingError::Solver("non-positive maturity".into()));
    }
    let sigma_value = market
        .equity_surface
        .as_ref()
        .map_or(0.0, |surface| surface.flat_volatility);
    let rf_value = if maturity > 0.0 {
        -market.discount_factor(maturity).max(1e-12).ln() / maturity
    } else {
        0.0
    };
    let hazard_value = market.hazard_rate(maturity * 0.5).max(0.0);
    let recovery_value = market
        .credit_recovery
        .unwrap_or(contract.spec.spec.default_terms.recovery_rate)
        .clamp(0.0, 1.0);
    let borrow_value = market
        .borrow_rate(maturity * 0.5)
        .map_err(CbPricingError::Market)?;
    type D = Dual<6>;
    let spot = D::variable(market.spot, 0);
    let sigma = D::variable(sigma_value, 1);
    let rf = D::variable(rf_value, 2);
    let hazard = D::variable(hazard_value, 3);
    let recovery = D::variable(recovery_value, 4);
    let conversion_price = D::variable(contract.state.conversion_price, 5);
    let discount = (-rf * maturity).exp();
    let survival = (-hazard * maturity).exp();
    let bond_cash = contract
        .event_book
        .events
        .iter()
        .filter(|event| event.date > contract.valuation_date)
        .filter(|event| matches!(event.kind, EventKind::Coupon | EventKind::Redemption))
        .map(|event| event.cash_amount)
        .sum::<f64>();
    let principal = contract.state.outstanding_principal.max(0.0);
    let bond_leg = D::from_f64(bond_cash) * discount * survival;
    let recovery_leg = D::from_f64(principal) * recovery * (D::one() - survival) * discount;
    let expiry = D::from_f64(maturity);
    let borrow = D::from_f64(borrow_value);
    let vol_call = black_scholes_price(spot, conversion_price, sigma, expiry, rf, borrow, true);
    let vol_put = black_scholes_price(spot, conversion_price, sigma, expiry, rf, borrow, false);
    let ratio = D::from_f64(contract.state.conversion_ratio * contract.state.conversion_price)
        / conversion_price.max_val(D::from_f64(1e-12));
    let conversion = ratio * spot;
    let option_raw = ratio * (vol_call + D::from_f64(0.5) * vol_put);
    let cap = smooth_max(conversion, option_raw, smoothing_width);
    let call_ceiling = contract
        .spec
        .spec
        .issuer_calls
        .iter()
        .map(|call| call.price)
        .min_by(f64::total_cmp)
        .unwrap_or(f64::INFINITY);
    let put_floor = contract
        .spec
        .spec
        .holder_puts
        .iter()
        .map(|put| put.price)
        .max_by(f64::total_cmp)
        .unwrap_or(0.0);
    let capped = if call_ceiling.is_finite() {
        smooth_min(cap, D::from_f64(call_ceiling), smoothing_width)
    } else {
        cap
    };
    let floor = smooth_max(capped, D::from_f64(put_floor), smoothing_width);
    let result = bond_leg + recovery_leg + floor;
    if !result.val.is_finite() || result.d.iter().any(|value| !value.is_finite()) {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(SmoothAdCbGreeks {
        approx_price: result.val,
        delta: result.d[0],
        vega: result.d[1],
        rho: result.d[2],
        omicron_credit: result.d[3],
        upsilon_recovery: result.d[4],
        chi_conversion_price: result.d[5],
    })
}

pub fn try_price_cb(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    request: &CbPricingRequest,
) -> Result<ConvertibleBondReport, CbPricingError> {
    crate::pide::require_immediate_conversion(contract)?;
    price_with_callback(contract, market, request, &|c, m, d| {
        dispatch_cb_model(c, m, &request.model, d)
    })
}

pub(crate) type PriceComponents = (f64, f64, f64, ModelDiagnostics);

pub(crate) fn price_with_callback(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    request: &CbPricingRequest,
    price: &impl Fn(
        &ResolvedConvertibleBond,
        &ConvertibleMarketSnapshot,
        &DiagnosticsRequest,
    ) -> Result<PriceComponents, CbPricingError>,
) -> Result<ConvertibleBondReport, CbPricingError> {
    market.validate_for_pricing()?;
    if market.valuation_date != contract.valuation_date {
        return Err(CbPricingError::InvalidRequest(
            "market and resolved contract valuation dates must match".into(),
        ));
    }
    if market.venue != contract.spec.spec.venue || market.currency != contract.spec.spec.currency {
        return Err(CbPricingError::InvalidRequest(
            "market venue/currency must match the resolved contract".into(),
        ));
    }
    if !contract.spec.spec.face_per_unit.is_finite() || contract.spec.spec.face_per_unit <= 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "face_per_unit must be finite and positive".into(),
        ));
    }
    if request.clean_price.is_some_and(|price| !price.is_finite()) {
        return Err(CbPricingError::InvalidRequest(
            "clean_price must be finite when supplied".into(),
        ));
    }
    request.risk.validate()?;
    let (model_price, bond_floor, equity_value, diagnostics) =
        price(contract, market, &request.diagnostics)?;
    if !model_price.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    let parity = contract.state.conversion_ratio * market.effective_spot()
        / contract.spec.spec.face_per_unit
        * 100.0;
    let premium = cash_to_per_100(contract, model_price) - parity;
    if !parity.is_finite() || !premium.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    let capability = match diagnostics.capability.status {
        crate::diagnostics::CapabilityStatus::Supported => ModelCapability::Exact,
        crate::diagnostics::CapabilityStatus::Approximation => ModelCapability::Approximate,
        crate::diagnostics::CapabilityStatus::UnsupportedClause
        | crate::diagnostics::CapabilityStatus::UnsupportedInstrumentClass
        | crate::diagnostics::CapabilityStatus::MissingMarketInput
        | crate::diagnostics::CapabilityStatus::ResourceLimit => ModelCapability::Unsupported,
    };
    let mut report = ConvertibleBondReport {
        fair_value: Some(model_price),
        model_price,
        parity,
        premium,
        bond_floor,
        equity_value,
        greeks: Greeks::default(),
        diagnostics,
        parity_report: request
            .clean_price
            .map(|price| parity_report(contract, market, price)),
        capability,
    };
    if request.risk.include_greeks {
        let mut diagnostics = request.diagnostics;
        diagnostics.include_convergence = false;
        diagnostics.include_probabilities = false;
        diagnostics.include_lattice_summary = false;
        report.greeks = bump_greeks_with(
            contract,
            market,
            &request.risk,
            report.model_price,
            &|c, m| price(c, m, &diagnostics).map(|p| p.0),
        )?;
    }
    Ok(report)
}

fn scaled_slv(
    slv: &CalibratedSlvModel<f64>,
    market: &ConvertibleMarketSnapshot,
    reference: f64,
) -> Result<CalibratedSlvModel<f64>, CbPricingError> {
    if !reference.is_finite() || reference <= 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "SLV reference volatility must be finite and positive".into(),
        ));
    }
    let h = slv.heston;
    if [h.v0, h.kappa, h.theta, h.sigma_v]
        .iter()
        .any(|v| !v.is_finite() || *v < 0.0)
        || !h.rho.is_finite()
        || !(-1.0..=1.0).contains(&h.rho)
        || !slv.mixing_fraction.is_finite()
        || !(0.0..=1.0).contains(&slv.mixing_fraction)
    {
        return Err(CbPricingError::InvalidRequest(
            "invalid unscaled SLV variance parameters".into(),
        ));
    }
    let sigma = market
        .equity_surface
        .as_ref()
        .ok_or_else(|| CbPricingError::InvalidRequest("SLV requires equity volatility".into()))?
        .flat_volatility;
    let c = sigma / reference;
    let mut scaled = slv.clone();
    scaled.heston.v0 *= c * c;
    scaled.heston.theta *= c * c;
    scaled.heston.sigma_v *= c;
    Ok(scaled)
}

/// Price a calibrated leverage surface with a frozen volatility-risk anchor.
pub fn price_resolved_with_calibrated_slv(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    slv: &CalibratedSlvModel<f64>,
    reference_volatility: f64,
    lsmc: &LsmcConfig,
    risk: &RiskRequest,
    diagnostics: &DiagnosticsRequest,
) -> Result<ConvertibleBondReport, CbPricingError> {
    crate::pide::require_immediate_conversion(contract)?;
    let request = CbPricingRequest {
        risk: *risk,
        diagnostics: *diagnostics,
        ..Default::default()
    };
    price_with_callback(contract, market, &request, &|c, m, _| {
        let scaled = scaled_slv(slv, m, reference_volatility)?;
        let r = price_lsmc_cb_with_slv(c, m, lsmc, &scaled)?;
        Ok((r.total_price, r.bond_floor, r.equity_value, r.diagnostics))
    })
}

pub fn compute_greeks_with_calibrated_slv(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    slv: &CalibratedSlvModel<f64>,
    reference_volatility: f64,
    lsmc: &LsmcConfig,
    risk: &RiskRequest,
) -> Result<Greeks, CbPricingError> {
    let risk = RiskRequest {
        include_greeks: true,
        ..*risk
    };
    Ok(price_resolved_with_calibrated_slv(
        contract,
        market,
        slv,
        reference_volatility,
        lsmc,
        &risk,
        &DiagnosticsRequest::default(),
    )?
    .greeks)
}

/// Price an ordered batch without portfolio or cache metadata.
/// Inputs are lowered immutable slices; allocation is limited to the result
/// vector owned by the caller boundary.
pub fn price_cb_batch(
    contracts: &[ResolvedConvertibleBond],
    markets: &[ConvertibleMarketSnapshot],
    request: &CbPricingRequest,
) -> Result<Vec<ConvertibleBondReport>, CbPricingError> {
    if contracts.len() != markets.len() {
        return Err(CbPricingError::InvalidRequest(
            "contracts and markets must have equal lengths".into(),
        ));
    }
    contracts
        .iter()
        .zip(markets)
        .map(|(contract, market)| try_price_cb(contract, market, request))
        .collect()
}

pub(crate) fn bump_greeks_with(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    risk: &RiskRequest,
    base: f64,
    price: &impl Fn(&ResolvedConvertibleBond, &ConvertibleMarketSnapshot) -> Result<f64, CbPricingError>,
) -> Result<Greeks, CbPricingError> {
    risk.validate()?;
    let require_span = |span: f64, name: &str| {
        if span.is_finite() && span > 0.0 {
            Ok(())
        } else {
            Err(CbPricingError::InvalidRequest(format!(
                "{name} bump has no finite positive realized span"
            )))
        }
    };
    let spot_up_market = bump_spot(market, risk.spot_bump);
    let spot_down_market = bump_spot(market, -risk.spot_bump);
    let spot_span = spot_up_market.spot - spot_down_market.spot;
    require_span(spot_span, "spot")?;
    let up_spot = price(contract, &spot_up_market)?;
    let down_spot = price(contract, &spot_down_market)?;
    let spot_step = 0.5 * spot_span;
    let delta = (up_spot - down_spot) / (2.0 * spot_step);
    let gamma = (up_spot - 2.0 * base + down_spot) / (spot_step * spot_step);
    let vol_up_market = market.with_parallel_vol_shift(risk.vol_bump)?;
    let vol_down_market = market.with_parallel_vol_shift(-risk.vol_bump)?;
    let vol_up = vol_up_market
        .equity_surface
        .as_ref()
        .ok_or_else(|| {
            CbPricingError::Market(CbMarketError::MissingMarketInput(
                "equity volatility".into(),
            ))
        })?
        .flat_volatility;
    let vol_down = vol_down_market
        .equity_surface
        .as_ref()
        .ok_or_else(|| {
            CbPricingError::Market(CbMarketError::MissingMarketInput(
                "equity volatility".into(),
            ))
        })?
        .flat_volatility;
    let vol_span = vol_up - vol_down;
    require_span(vol_span, "volatility")?;
    let up_vol = price(contract, &vol_up_market)?;
    let down_vol = price(contract, &vol_down_market)?;
    let vega = (up_vol - down_vol) / vol_span;
    let rate_denom = 2.0 * risk.rate_bump;
    let rate_up_market = bump_discount(market, risk.rate_bump);
    let rate_down_market = bump_discount(market, -risk.rate_bump);
    let discount_span = rate_down_market
        .discount_curve
        .discounts
        .iter()
        .zip(&rate_up_market.discount_curve.discounts)
        .map(|(down, up)| down - up)
        .fold(0.0, f64::max);
    require_span(discount_span, "rate")?;
    let up_rate = price(contract, &rate_up_market)?;
    let down_rate = price(contract, &rate_down_market)?;
    let rho = (up_rate - down_rate) / rate_denom;
    let credit_down_bump = parallel_credit_down_bump(market, risk.credit_bump);
    let credit_up_market = bump_credit(market, risk.credit_bump);
    let credit_down_market = bump_credit(market, -credit_down_bump);
    let credit_up = credit_up_market.credit_curve.as_ref().ok_or_else(|| {
        CbPricingError::Market(CbMarketError::MissingMarketInput("credit curve".into()))
    })?;
    let credit_down = credit_down_market.credit_curve.as_ref().ok_or_else(|| {
        CbPricingError::Market(CbMarketError::MissingMarketInput("credit curve".into()))
    })?;
    let credit_span = credit_up
        .hazard_rates
        .iter()
        .zip(&credit_down.hazard_rates)
        .map(|(up, down)| up - down)
        .fold(0.0, f64::max);
    require_span(credit_span, "credit")?;
    let up_credit = price(contract, &credit_up_market)?;
    let down_credit = price(contract, &credit_down_market)?;
    let cs01 = (up_credit - down_credit) / (risk.credit_bump + credit_down_bump);
    let theta = (rolled_price_with(contract, market, risk.theta_days as i32, price)? - base)
        / risk.theta_days;
    let key_rate_dv01 = market
        .discount_curve
        .times
        .iter()
        .enumerate()
        .map(|(index, _)| {
            let up = price(contract, &bump_discount_node(market, index, risk.rate_bump))?;
            let down = price(
                contract,
                &bump_discount_node(market, index, -risk.rate_bump),
            )?;
            Ok((up - down) / rate_denom * 1e-4)
        })
        .collect::<Result<Vec<_>, CbPricingError>>()?;
    if [delta, gamma, vega, theta, rho, cs01]
        .iter()
        .chain(key_rate_dv01.iter())
        .any(|value| !value.is_finite())
    {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(Greeks {
        delta,
        gamma,
        vega,
        theta,
        rho,
        cs01,
        key_rate_dv01,
    })
}

fn dispatch_cb_model(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    model: &CbModel,
    diagnostics: &DiagnosticsRequest,
) -> Result<(f64, f64, f64, ModelDiagnostics), CbPricingError> {
    crate::pide::require_immediate_conversion(contract)?;
    let result = match model {
        CbModel::TfLattice(config) => {
            let result = price_tf_lattice(contract, market, config, diagnostics)?;
            (
                result.total_price,
                result.bond_floor,
                result.equity_value,
                result.diagnostics,
            )
        }
        CbModel::AfvPde(config) => {
            let result = price_afv_pde(contract, market, config, diagnostics)?;
            (
                result.total_price,
                result.bond_floor,
                result.equity_value,
                result.diagnostics,
            )
        }
        CbModel::Lsmc(config) => {
            let result = price_lsmc_cb(contract, market, config)?;
            (
                result.total_price,
                result.bond_floor,
                result.equity_value,
                result.diagnostics,
            )
        }
        CbModel::HwHazardAmc { model, lsmc } => {
            let r = price_hybrid_amc_cb(contract, market, model, None, lsmc)?;
            (r.total_price, r.bond_floor, r.equity_value, r.diagnostics)
        }
        CbModel::SlvLsmc(config) => {
            let slv = scaled_slv(&config.calibrated()?, market, config.reference_volatility)?;
            let r = price_lsmc_cb_with_slv(contract, market, &config.lsmc, &slv)?;
            (r.total_price, r.bond_floor, r.equity_value, r.diagnostics)
        }
        CbModel::WillowTree(config) => {
            let result = price_willow_tree_cb(contract, market, config, diagnostics)?;
            (
                result.total_price,
                result.bond_floor,
                result.option_value,
                result.diagnostics,
            )
        }
        CbModel::Ctmc(config) => {
            let result = price_ctmc_cb(contract, market, config, diagnostics)?;
            (
                result.total_price,
                result.bond_floor,
                result.equity_value,
                result.diagnostics,
            )
        }
        CbModel::TwoFactor(config) => {
            let result = price_two_factor_cb_only(contract, market, config)?;
            (
                result.total_price,
                result.bond_floor,
                result.equity_value,
                result.diagnostics,
            )
        }
        CbModel::Heston(config) => {
            let result = price_heston_cb_only(contract, market, config)?;
            (
                result.total_price,
                result.bond_floor,
                result.equity_value,
                result.diagnostics,
            )
        }
        CbModel::CoupledClauseAfv(config) => {
            let result: CoupledClausePdeResult =
                price_coupled_clause_afv_pde(contract, market, config)?;
            let unscale = contract.spec.spec.face_per_unit / 100.0;
            (
                result.total_price * unscale,
                result.bond_floor * unscale,
                result.equity_option_value * unscale,
                result.diagnostics,
            )
        }
    };
    if ![result.0, result.1, result.2].iter().all(|v| v.is_finite()) {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(result)
}

fn price_without_risk(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    request: &CbPricingRequest,
) -> Result<f64, CbPricingError> {
    if claims_settled(contract) {
        return Ok(0.0);
    }
    Ok(dispatch_cb_model(contract, market, &request.model, &request.diagnostics)?.0)
}

/// Extract the point-in-time feature vector consumed by the offline
/// surrogate.  Only contract state and market observables available at the
/// valuation date are used; trusted prices are supplied by the caller.
pub fn extract_cb_feature_record(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    trusted_model_price: f64,
    trusted_bond_floor: f64,
    trusted_equity_value: f64,
) -> CbFeatureRecord {
    let spot = market.spot;
    let flat_volatility = market
        .equity_surface
        .as_ref()
        .map_or(0.0, |surface| surface.flat_volatility);
    let discount_1y = market.discount_factor(1.0).max(1e-300);
    let zero_rate_1y = -discount_1y.ln();
    let hazard_rate_1y = market.hazard_rate(1.0).max(0.0);
    let remaining_maturity_years = contract
        .event_grid
        .times
        .last()
        .copied()
        .unwrap_or_else(|| {
            (contract.spec.spec.maturity_date - contract.valuation_date) as f64 / 365.0
        })
        .max(0.0);
    let conversion_price = contract.state.conversion_price.max(1e-12);
    let call_active = contract.state.soft_call_active
        || contract.spec.spec.issuer_calls.iter().any(|call| {
            contract.valuation_date >= call.start_date && contract.valuation_date <= call.end_date
        });
    let put_active = contract.state.conditional_put_active
        || contract.spec.spec.holder_puts.iter().any(|put| {
            contract.valuation_date >= put.start_date && contract.valuation_date <= put.end_date
        });
    let reset_active = contract.state.reset_active
        || contract
            .spec
            .spec
            .resets
            .iter()
            .any(|reset| contract.valuation_date >= reset.effective_date);
    CbFeatureRecord {
        frozen_inputs: Some(Box::new(CbSurrogateFrozenInputs {
            spec: contract.spec.spec.clone(),
            market: market.clone(),
        })),
        spot,
        moneyness: spot / conversion_price,
        flat_volatility,
        zero_rate_1y,
        hazard_rate_1y,
        remaining_maturity_years,
        conversion_ratio: contract.state.conversion_ratio,
        accrued_per_100: accrued_interest_per_100(contract),
        remaining_coupon_count: contract
            .coupons
            .iter()
            .filter(|coupon| coupon.payment_date > contract.valuation_date)
            .count(),
        call_active,
        put_active,
        reset_active,
        event_state_version: contract.state.event_version.0.clone(),
        event_state_key: Some(contract.event_state_key(&contract.calendar)),
        trusted_model_price,
        trusted_bond_floor,
        trusted_equity_value,
    }
}

/// Generate an ordered, offline feature dataset using a trusted numerical
/// backend for every scenario.  The exact min/max box is retained so a later
/// surrogate can reject extrapolation rather than silently guessing.
pub fn generate_cb_surrogate_dataset(
    contract: &ResolvedConvertibleBond,
    base_market: &ConvertibleMarketSnapshot,
    perturbations: &[CbScenarioPerturbation],
    trusted_model: CbModel,
    diagnostics: &DiagnosticsRequest,
) -> Result<CbSurrogateDataset, CbPricingError> {
    if perturbations.is_empty() {
        return Err(CbPricingError::InvalidRequest(
            "surrogate perturbation grid must not be empty".into(),
        ));
    }
    let request = CbPricingRequest {
        model: trusted_model,
        risk: RiskRequest {
            include_greeks: false,
            ..RiskRequest::default()
        },
        diagnostics: *diagnostics,
        clean_price: None,
    };
    let mut records = Vec::with_capacity(perturbations.len());
    for perturbation in perturbations {
        let market = scenario_market(base_market, perturbation)?;
        let trusted = try_price_cb(contract, &market, &request)?;
        records.push(extract_cb_feature_record(
            contract,
            &market,
            trusted.model_price,
            trusted.bond_floor,
            trusted.equity_value,
        ));
    }
    let bounds = |values: Vec<f64>, name: &str| -> Result<(f64, f64), CbPricingError> {
        if values.is_empty() || values.iter().any(|value| !value.is_finite()) {
            return Err(CbPricingError::InvalidRequest(format!(
                "surrogate {name} features must be finite"
            )));
        }
        let mut lower = values[0];
        let mut upper = values[0];
        for value in values.into_iter().skip(1) {
            lower = lower.min(value);
            upper = upper.max(value);
        }
        Ok((lower, upper))
    };
    let spot_bounds = bounds(records.iter().map(|record| record.spot).collect(), "spot")?;
    let vol_bounds = bounds(
        records
            .iter()
            .map(|record| record.flat_volatility)
            .collect(),
        "volatility",
    )?;
    let rate_bounds = bounds(
        records.iter().map(|record| record.zero_rate_1y).collect(),
        "rate",
    )?;
    let credit_bounds = bounds(
        records.iter().map(|record| record.hazard_rate_1y).collect(),
        "credit",
    )?;
    Ok(CbSurrogateDataset {
        event_state_version: contract.state.event_version.0.clone(),
        event_state_key: Some(contract.event_state_key(&contract.calendar)),
        spot_bounds,
        vol_bounds,
        rate_bounds,
        credit_bounds,
        records,
    })
}

/// Fit a total-degree four-dimensional Chebyshev expansion with a deterministic
/// ridge-regularized normal-equation solve.
pub fn train_cb_chebyshev_surrogate(
    dataset: &CbSurrogateDataset,
    held_out_records: &[CbFeatureRecord],
    max_degree: usize,
    ridge_lambda: f64,
    max_allowed_envelope: f64,
    fallback_model: CbModel,
) -> Result<CbChebyshevSurrogate, CbPricingError> {
    if !(1..=3).contains(&max_degree)
        || !ridge_lambda.is_finite()
        || ridge_lambda < 0.0
        || !max_allowed_envelope.is_finite()
        || max_allowed_envelope < 0.0
        || dataset.records.is_empty()
        || held_out_records.is_empty()
    {
        return Err(CbPricingError::InvalidRequest(
            "Chebyshev degree, ridge, envelope, or dataset is outside its domain".into(),
        ));
    }
    for (lower, upper) in [
        dataset.spot_bounds,
        dataset.vol_bounds,
        dataset.rate_bounds,
        dataset.credit_bounds,
    ] {
        if !lower.is_finite() || !upper.is_finite() || lower > upper {
            return Err(CbPricingError::InvalidRequest(
                "surrogate training bounds are outside their domain".into(),
            ));
        }
    }
    if dataset.event_state_key.is_none()
        || dataset.records.iter().any(|record| {
            record.event_state_version != dataset.event_state_version
                || record.event_state_key != dataset.event_state_key
        })
        || held_out_records.iter().any(|record| {
            record.event_state_version != dataset.event_state_version
                || record.event_state_key != dataset.event_state_key
        })
    {
        return Err(CbPricingError::InvalidRequest(
            "surrogate records have inconsistent event-state keys or versions".into(),
        ));
    }
    let frozen = dataset
        .records
        .first()
        .and_then(|record| record.frozen_inputs.as_ref())
        .ok_or_else(|| {
            CbPricingError::InvalidRequest("surrogate training requires frozen typed inputs".into())
        })?;
    if dataset
        .records
        .iter()
        .chain(held_out_records)
        .any(|record| {
            record.frozen_inputs.as_ref().is_none_or(|inputs| {
                inputs.spec != frozen.spec
                    || !surrogate_market_matches(&frozen.market, &inputs.market)
            })
        })
    {
        return Err(CbPricingError::InvalidRequest(
            "surrogate samples mix different frozen input families".into(),
        ));
    }
    let multi_indices = chebyshev_multi_indices(max_degree);
    let rows = dataset
        .records
        .iter()
        .map(|record| chebyshev_basis_row(record, dataset, max_degree))
        .collect::<Vec<_>>();
    let price_coefficients = solve_ridge_coefficients(
        &rows,
        &dataset
            .records
            .iter()
            .map(|record| record.trusted_model_price)
            .collect::<Vec<_>>(),
        ridge_lambda,
    )?;
    let bond_floor_coefficients = solve_ridge_coefficients(
        &rows,
        &dataset
            .records
            .iter()
            .map(|record| record.trusted_bond_floor)
            .collect::<Vec<_>>(),
        ridge_lambda,
    )?;
    let mut squared_error = 0.0;
    for (row, record) in rows.iter().zip(dataset.records.iter()) {
        let prediction = dot_coefficients(row, &price_coefficients);
        let residual = prediction - record.trusted_model_price;
        squared_error += residual * residual;
    }
    let in_sample_rmse = (squared_error / dataset.records.len() as f64).sqrt();
    let held_out_max_abs_error = held_out_records
        .iter()
        .map(|record| {
            let row = chebyshev_basis_row(record, dataset, max_degree);
            (dot_coefficients(&row, &price_coefficients) - record.trusted_model_price).abs()
        })
        .fold(0.0, f64::max);
    let certified_error_envelope = in_sample_rmse.max(held_out_max_abs_error);
    Ok(CbChebyshevSurrogate {
        frozen_inputs: dataset
            .records
            .first()
            .and_then(|r| r.frozen_inputs.clone()),
        model_version: "cb-chebyshev/v1".into(),
        event_state_version: dataset.event_state_version.clone(),
        event_state_key: dataset.event_state_key.clone(),
        max_degree,
        spot_bounds: dataset.spot_bounds,
        vol_bounds: dataset.vol_bounds,
        rate_bounds: dataset.rate_bounds,
        credit_bounds: dataset.credit_bounds,
        multi_indices,
        price_coefficients,
        bond_floor_coefficients,
        in_sample_rmse,
        held_out_max_abs_error,
        certified_error_envelope,
        max_allowed_envelope,
        fallback_model,
    })
}

/// Evaluate the empirically validated expansion with second-order AD, or delegate to the
/// trusted fallback whenever state, domain, or certification checks fail.
pub fn price_cb_with_certified_surrogate(
    surrogate: &CbChebyshevSurrogate,
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    request: &CbPricingRequest,
) -> Result<CbSurrogateValuationReport, CbPricingError> {
    crate::pide::require_immediate_conversion(contract)?;
    market.validate_for_pricing()?;
    if market.valuation_date != contract.valuation_date
        || market.venue != contract.spec.spec.venue
        || market.currency != contract.spec.spec.currency
    {
        return Err(CbPricingError::InvalidRequest(
            "market identity must match the resolved contract".into(),
        ));
    }
    if !(1..=3).contains(&surrogate.max_degree)
        || surrogate.multi_indices.len() != surrogate.price_coefficients.len()
        || surrogate.multi_indices.len() != surrogate.bond_floor_coefficients.len()
        || surrogate.multi_indices.iter().any(|index| {
            index.iter().any(|degree| *degree > surrogate.max_degree)
                || index.iter().sum::<usize>() > surrogate.max_degree
        })
    {
        return Err(CbPricingError::InvalidRequest(
            "surrogate basis metadata is inconsistent".into(),
        ));
    }
    let feature = extract_cb_feature_record(contract, market, 0.0, 0.0, 0.0);
    let values = [
        feature.spot,
        feature.flat_volatility,
        feature.zero_rate_1y,
        feature.hazard_rate_1y,
    ];
    let bounds = [
        surrogate.spot_bounds,
        surrogate.vol_bounds,
        surrogate.rate_bounds,
        surrogate.credit_bounds,
    ];
    let inside_box = values
        .iter()
        .zip(bounds.iter())
        .all(|(value, (lower, upper))| *value >= *lower - 1e-12 && *value <= *upper + 1e-12);
    let frozen_matches = surrogate.frozen_inputs.as_ref().is_some_and(|inputs| {
        inputs.spec == contract.spec.spec && surrogate_market_matches(&inputs.market, market)
    });
    let state_matches = frozen_matches
        && surrogate.event_state_key.is_some()
        && feature.event_state_key == surrogate.event_state_key
        && feature.event_state_version == surrogate.event_state_version;
    let envelope_ok = surrogate.certified_error_envelope.is_finite()
        && surrogate.certified_error_envelope >= 0.0
        && surrogate.certified_error_envelope <= surrogate.max_allowed_envelope;
    if !(state_matches && inside_box && envelope_ok) {
        let mut reasons = Vec::new();
        if !state_matches {
            reasons.push("event-state key/version or conversion-context mismatch".to_string());
        }
        if !inside_box {
            for (name, (value, (lower, upper))) in [
                ("spot", (values[0], bounds[0])),
                ("volatility", (values[1], bounds[1])),
                ("rate", (values[2], bounds[2])),
                ("credit", (values[3], bounds[3])),
            ] {
                if value < lower - 1e-12 || value > upper + 1e-12 {
                    reasons.push(format!(
                        "{name} query {value:.8} is outside [{lower:.8}, {upper:.8}]"
                    ));
                }
            }
        }
        if !envelope_ok {
            reasons.push("certified error envelope exceeds its allowed bound".to_string());
        }
        let fallback_request = CbPricingRequest {
            model: surrogate.fallback_model,
            ..*request
        };
        let trusted = try_price_cb(contract, market, &fallback_request)?;
        return Ok(CbSurrogateValuationReport {
            model_price: trusted.model_price,
            bond_floor: trusted.bond_floor,
            equity_value: trusted.equity_value,
            delta: trusted.greeks.delta,
            gamma: trusted.greeks.gamma,
            vega: trusted.greeks.vega,
            rho: trusted.greeks.rho,
            cs01: trusted.greeks.cs01,
            certified_error_envelope: surrogate.certified_error_envelope,
            in_training_domain: false,
            fallback_triggered: true,
            extrapolation_warning: Some(reasons.join("; ")),
        });
    }

    type D = Dual2<4>;
    let variables = [
        D::variable(feature.spot, 0),
        D::variable(feature.flat_volatility, 1),
        D::variable(feature.zero_rate_1y, 2),
        D::variable(feature.hazard_rate_1y, 3),
    ];
    let mapped = [
        map_dual_to_unit(variables[0], surrogate.spot_bounds),
        map_dual_to_unit(variables[1], surrogate.vol_bounds),
        map_dual_to_unit(variables[2], surrogate.rate_bounds),
        map_dual_to_unit(variables[3], surrogate.credit_bounds),
    ];
    let chebyshev = (0..4)
        .map(|dimension| dual_chebyshev_values(mapped[dimension], surrogate.max_degree))
        .collect::<Vec<_>>();
    let price = evaluate_chebyshev_dual(
        &surrogate.price_coefficients,
        &surrogate.multi_indices,
        &chebyshev,
    );
    let bond_floor = evaluate_chebyshev_dual(
        &surrogate.bond_floor_coefficients,
        &surrogate.multi_indices,
        &chebyshev,
    );
    if !price.val.is_finite()
        || !bond_floor.val.is_finite()
        || price
            .d1
            .iter()
            .chain(price.d2.iter().flatten())
            .any(|x| !x.is_finite())
    {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(CbSurrogateValuationReport {
        model_price: price.val,
        bond_floor: bond_floor.val,
        equity_value: (price.val - bond_floor.val).max(0.0),
        delta: price.d1[0],
        gamma: price.d2[0][0],
        vega: price.d1[1],
        rho: price.d1[2],
        cs01: price.d1[3],
        certified_error_envelope: surrogate.certified_error_envelope,
        in_training_domain: true,
        fallback_triggered: false,
        extrapolation_warning: None,
    })
}

fn scenario_market(
    base_market: &ConvertibleMarketSnapshot,
    perturbation: &CbScenarioPerturbation,
) -> Result<ConvertibleMarketSnapshot, CbPricingError> {
    if !perturbation.spot_multiplier.is_finite()
        || perturbation.spot_multiplier <= 0.0
        || !perturbation.vol_shift.is_finite()
        || !perturbation.rate_shift.is_finite()
        || !perturbation.credit_spread_shift.is_finite()
    {
        return Err(CbPricingError::InvalidRequest(
            "scenario perturbation is outside its finite domain".into(),
        ));
    }
    let mut market = base_market.with_parallel_vol_shift(perturbation.vol_shift)?;
    market.spot *= perturbation.spot_multiplier;
    if let Some(surface) = &mut market.equity_surface {
        surface.spot = market.spot;
    }
    for (time, discount) in market
        .discount_curve
        .times
        .iter()
        .copied()
        .zip(market.discount_curve.discounts.iter_mut())
    {
        *discount *= (-perturbation.rate_shift * time).exp();
    }
    Ok(bump_credit(&market, perturbation.credit_spread_shift))
}

fn chebyshev_multi_indices(max_degree: usize) -> Vec<[usize; 4]> {
    let mut indices = Vec::new();
    for i_s in 0..=max_degree {
        for i_v in 0..=max_degree {
            for i_r in 0..=max_degree {
                for i_h in 0..=max_degree {
                    if i_s + i_v + i_r + i_h <= max_degree {
                        indices.push([i_s, i_v, i_r, i_h]);
                    }
                }
            }
        }
    }
    indices
}

fn map_to_unit(value: f64, bounds: (f64, f64)) -> f64 {
    let (lower, upper) = bounds;
    if (upper - lower).abs() <= 1e-14 {
        0.0
    } else {
        (2.0 * value - upper - lower) / (upper - lower)
    }
}

fn chebyshev_values(value: f64, degree: usize) -> Vec<f64> {
    let mut values = vec![0.0; degree + 1];
    values[0] = 1.0;
    if degree >= 1 {
        values[1] = value;
    }
    for index in 2..=degree {
        values[index] = 2.0 * value * values[index - 1] - values[index - 2];
    }
    values
}

fn chebyshev_basis_row(
    record: &CbFeatureRecord,
    dataset: &CbSurrogateDataset,
    max_degree: usize,
) -> Vec<f64> {
    let values = [
        map_to_unit(record.spot, dataset.spot_bounds),
        map_to_unit(record.flat_volatility, dataset.vol_bounds),
        map_to_unit(record.zero_rate_1y, dataset.rate_bounds),
        map_to_unit(record.hazard_rate_1y, dataset.credit_bounds),
    ];
    let basis = values.map(|value| chebyshev_values(value, max_degree));
    chebyshev_multi_indices(max_degree)
        .iter()
        .map(|index| {
            index
                .iter()
                .enumerate()
                .fold(1.0, |product, (dimension, degree)| {
                    product * basis[dimension][*degree]
                })
        })
        .collect()
}

fn dot_coefficients(row: &[f64], coefficients: &[f64]) -> f64 {
    row.iter()
        .zip(coefficients.iter())
        .map(|(left, right)| left * right)
        .sum()
}

fn solve_ridge_coefficients(
    rows: &[Vec<f64>],
    targets: &[f64],
    ridge_lambda: f64,
) -> Result<Vec<f64>, CbPricingError> {
    let dimension = rows.first().map_or(0, Vec::len);
    if dimension == 0 || rows.len() != targets.len() {
        return Err(CbPricingError::InvalidRequest(
            "surrogate design matrix is empty or inconsistent".into(),
        ));
    }
    let mut normal = vec![vec![0.0; dimension]; dimension];
    let mut rhs = vec![0.0; dimension];
    for (row, target) in rows.iter().zip(targets.iter().copied()) {
        if row.len() != dimension || !target.is_finite() {
            return Err(CbPricingError::InvalidRequest(
                "surrogate design row is inconsistent or non-finite".into(),
            ));
        }
        for i in 0..dimension {
            rhs[i] += row[i] * target;
            for j in 0..dimension {
                normal[i][j] += row[i] * row[j];
            }
        }
    }
    for (index, row) in normal.iter_mut().enumerate() {
        row[index] += ridge_lambda;
    }
    solve_dense_system(&mut normal, &mut rhs)
}

fn solve_dense_system(
    matrix: &mut [Vec<f64>],
    rhs: &mut [f64],
) -> Result<Vec<f64>, CbPricingError> {
    let dimension = rhs.len();
    for column in 0..dimension {
        let pivot = (column..dimension)
            .max_by(|left, right| {
                matrix[*left][column]
                    .abs()
                    .total_cmp(&matrix[*right][column].abs())
            })
            .unwrap_or(column);
        if matrix[pivot][column].abs() <= 1e-14 || !matrix[pivot][column].is_finite() {
            return Err(CbPricingError::Solver(
                "Chebyshev normal equations are singular".into(),
            ));
        }
        matrix.swap(column, pivot);
        rhs.swap(column, pivot);
        let diagonal = matrix[column][column];
        for value in matrix[column].iter_mut().skip(column) {
            *value /= diagonal;
        }
        rhs[column] /= diagonal;
        for row in 0..dimension {
            if row == column {
                continue;
            }
            let factor = matrix[row][column];
            if factor == 0.0 {
                continue;
            }
            for j in column..dimension {
                matrix[row][j] -= factor * matrix[column][j];
            }
            rhs[row] -= factor * rhs[column];
        }
    }
    Ok(rhs.to_vec())
}

fn map_dual_to_unit<const N: usize>(value: Dual2<N>, bounds: (f64, f64)) -> Dual2<N> {
    let (lower, upper) = bounds;
    if (upper - lower).abs() <= 1e-14 {
        Dual2::from_f64(0.0)
    } else {
        (value - (upper + lower) * 0.5) * (2.0 / (upper - lower))
    }
}

fn dual_chebyshev_values<const N: usize>(value: Dual2<N>, degree: usize) -> Vec<Dual2<N>> {
    let mut values = vec![Dual2::from_f64(0.0); degree + 1];
    values[0] = Dual2::from_f64(1.0);
    if degree >= 1 {
        values[1] = value;
    }
    for index in 2..=degree {
        values[index] = 2.0 * value * values[index - 1] - values[index - 2];
    }
    values
}

fn evaluate_chebyshev_dual<const N: usize>(
    coefficients: &[f64],
    multi_indices: &[[usize; 4]],
    basis: &[Vec<Dual2<N>>],
) -> Dual2<N> {
    let mut result = Dual2::from_f64(0.0);
    for (coefficient, index) in coefficients.iter().zip(multi_indices.iter()) {
        let mut term = Dual2::from_f64(*coefficient);
        for dimension in 0..4 {
            term *= basis[dimension][index[dimension]];
        }
        result += term;
    }
    result
}

fn no_risk_request(request: &CbPricingRequest) -> CbPricingRequest {
    let mut no_risk_request = *request;
    no_risk_request.risk.include_greeks = false;
    no_risk_request.diagnostics.include_convergence = false;
    no_risk_request.diagnostics.include_probabilities = false;
    no_risk_request.diagnostics.include_lattice_summary = false;
    no_risk_request
}

fn bump_spot(market: &ConvertibleMarketSnapshot, relative: f64) -> ConvertibleMarketSnapshot {
    let mut bumped = market.clone();
    bumped.spot *= 1.0 + relative;
    if let Some(surface) = &mut bumped.equity_surface {
        surface.spot = bumped.spot;
    }
    bumped
}

fn bump_discount(market: &ConvertibleMarketSnapshot, bump: f64) -> ConvertibleMarketSnapshot {
    let mut bumped = market.clone();
    for (time, discount) in bumped
        .discount_curve
        .times
        .iter()
        .copied()
        .zip(bumped.discount_curve.discounts.iter_mut())
    {
        *discount *= (-bump * time).exp();
    }
    bumped
}

fn bump_discount_node(
    market: &ConvertibleMarketSnapshot,
    node: usize,
    bump: f64,
) -> ConvertibleMarketSnapshot {
    let mut bumped = market.clone();
    if let Some((time, discount)) = bumped
        .discount_curve
        .times
        .get(node)
        .copied()
        .zip(bumped.discount_curve.discounts.get_mut(node))
    {
        *discount *= (-bump * time).exp();
    }
    bumped
}

fn bump_credit(market: &ConvertibleMarketSnapshot, bump: f64) -> ConvertibleMarketSnapshot {
    crate::calibration::apply_oas_shift(market, bump, crate::calibration::OasShiftMode::CreditOnly)
}

fn bump_credit_node(
    market: &ConvertibleMarketSnapshot,
    node: usize,
    bump: f64,
) -> ConvertibleMarketSnapshot {
    let mut bumped = market.clone();
    if let Some(rate) = bumped
        .credit_curve
        .as_mut()
        .and_then(|curve| curve.hazard_rates.get_mut(node))
    {
        *rate = (*rate + bump).max(0.0);
    }
    bumped
}

fn parallel_credit_down_bump(market: &ConvertibleMarketSnapshot, bump: f64) -> f64 {
    market.credit_curve.as_ref().map_or(0.0, |curve| {
        curve.hazard_rates.iter().copied().fold(bump, f64::min)
    })
}

fn recovery_bump_span(base: f64, bump: f64) -> f64 {
    (base + bump).min(1.0) - (base - bump).max(0.0)
}

fn bump_recovery(
    market: &ConvertibleMarketSnapshot,
    base: f64,
    bump: f64,
) -> ConvertibleMarketSnapshot {
    let mut bumped = market.clone();
    bumped.credit_recovery = Some((base + bump).clamp(0.0, 1.0));
    bumped
}

fn bump_borrow(market: &ConvertibleMarketSnapshot, bump: f64) -> ConvertibleMarketSnapshot {
    let mut bumped = market.clone();
    let curve = bumped.borrow_curve.get_or_insert_with(|| CurveSnapshot {
        times: vec![0.0],
        values: vec![0.0],
        extrapolation: crate::market::CurveExtrapolation::FlatForward,
    });
    for value in &mut curve.values {
        *value += bump;
    }
    bumped
}

fn bump_conversion_price(contract: &ResolvedConvertibleBond, bump: f64) -> ResolvedConvertibleBond {
    let mut bumped = contract.clone();
    bumped.state.conversion_price = (bumped.state.conversion_price + bump).max(1e-8);
    bumped.state.conversion_ratio = contract.state.conversion_ratio
        * (contract.state.conversion_price / bumped.state.conversion_price);
    bumped
}

fn smooth_max<T: Real>(a: T, b: T, width: f64) -> T {
    smooth_max_lattice(a, b, width)
}

fn smooth_min<T: Real>(a: T, b: T, width: f64) -> T {
    -smooth_max(-a, -b, width)
}

fn risk_free_bond_value(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
) -> f64 {
    contract
        .event_book
        .events
        .iter()
        .filter(|event| {
            event.date > contract.valuation_date
                && matches!(event.kind, EventKind::Coupon | EventKind::Redemption)
        })
        .map(|event| {
            let time = (event.date - contract.valuation_date) as f64 / 365.0;
            event.cash_amount * market.discount_factor(time)
        })
        .sum::<f64>()
}

fn credit_discounted_bond_floor(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
) -> f64 {
    let recovery = market
        .credit_recovery
        .unwrap_or(contract.spec.spec.default_terms.recovery_rate)
        .clamp(0.0, 1.0);
    let mut floor = contract
        .event_book
        .events
        .iter()
        .filter(|event| {
            event.date > contract.valuation_date
                && matches!(event.kind, EventKind::Coupon | EventKind::Redemption)
        })
        .map(|event| {
            let time = (event.date - contract.valuation_date) as f64 / 365.0;
            event.cash_amount * market.discount_factor(time) * market.survival_probability(time)
        })
        .sum::<f64>();
    let maturity = contract.event_grid.times.last().copied().unwrap_or(0.0);
    // Recovery is paid on the notional outstanding after every principal
    // event effective at maturity, not on the valuation-date snapshot.
    let maturity_principal = contract.outstanding_principal_after_events_at(maturity);
    floor += maturity_principal
        * recovery
        * market.discount_factor(maturity)
        * (1.0 - market.survival_probability(maturity));
    floor
}

pub(crate) fn rolled_price_with(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    days: i32,
    price: &impl Fn(&ResolvedConvertibleBond, &ConvertibleMarketSnapshot) -> Result<f64, CbPricingError>,
) -> Result<f64, CbPricingError> {
    crate::pide::guard_pending_delivery_theta(
        contract,
        days,
        &crate::pide::DeliveryClauseConfig::default(),
    )?;
    let shifted =
        shift_contract_with_reference(contract, days, Some(market.effective_spot()), false)?;
    if claims_settled(&shifted) {
        return Ok(0.0);
    }
    let rolled = shift_market(market, days, f64::from(days) / 365.0)?;
    price(&shifted, &rolled)
}

fn claims_settled(contract: &ResolvedConvertibleBond) -> bool {
    contract.valuation_date >= contract.spec.spec.maturity_date
        && !contract
            .event_book
            .events
            .iter()
            .any(|e| e.date > contract.valuation_date)
        && !contract
            .payment_dates
            .iter()
            .any(|d| *d > contract.valuation_date)
}

/// Ex-claim lifecycle state and separately paid contractual cash.
pub struct CbLifecycleRoll {
    pub contract: ResolvedConvertibleBond,
    pub paid_cash: f64,
}
pub fn try_roll_cb_lifecycle(
    contract: &ResolvedConvertibleBond,
    shift_days: i32,
    cum_action_spot: Option<f64>,
) -> Result<CbLifecycleRoll, CbPricingError> {
    let rolled = shift_contract_with_reference(contract, shift_days, cum_action_spot, true)?;
    Ok(CbLifecycleRoll {
        paid_cash: lifecycle_paid_cash(contract, rolled.valuation_date),
        contract: rolled,
    })
}
/// Replay a complete supplied observation/action history rather than stale aggregate flags.
pub fn try_roll_cb_lifecycle_with_history(
    contract: &ResolvedConvertibleBond,
    valuation_date: Date,
    history: &crate::state::CbHistoricalState<'_>,
) -> Result<CbLifecycleRoll, CbPricingError> {
    if valuation_date < contract.valuation_date {
        return Err(CbPricingError::InvalidRequest(
            "backward lifecycle roll".into(),
        ));
    }
    let rolled = resolve_contract(
        contract.spec.clone(),
        &contract.calendar,
        valuation_date,
        Some(history),
    )?;
    Ok(CbLifecycleRoll {
        paid_cash: lifecycle_paid_cash_with_history(contract, valuation_date, history)?,
        contract: rolled,
    })
}
fn lifecycle_paid_cash(contract: &ResolvedConvertibleBond, date: Date) -> f64 {
    contract
        .event_book
        .events
        .iter()
        .filter(|e| {
            e.date > contract.valuation_date
                && e.date <= date
                && matches!(
                    e.kind,
                    EventKind::Coupon | EventKind::Redemption | EventKind::Default
                )
        })
        .map(|e| e.cash_amount)
        .sum()
}

/// Deterministic cash ledger for a historical replay.  A partial redemption
/// supplied only through `CbHistoricalState` is intentionally lowered by the
/// resolver as a zero-cash corporate-action event (the principal is already
/// reduced at the new valuation).  Add that missing cash leg here while
/// retaining the event-book coupon/redemption/default legs.
fn lifecycle_paid_cash_with_history(
    contract: &ResolvedConvertibleBond,
    date: Date,
    history: &crate::state::CbHistoricalState<'_>,
) -> Result<f64, CbPricingError> {
    if date < contract.valuation_date {
        return Err(CbPricingError::InvalidRequest(
            "backward lifecycle cash ledger".into(),
        ));
    }
    let mut actions: Vec<&CorporateAction> = contract
        .spec
        .spec
        .corporate_actions
        .iter()
        .chain(history.corporate_actions.iter())
        .filter(|action| {
            matches!(action, CorporateAction::PartialRedemption { .. })
                && action.date() > contract.valuation_date
                && action.date() <= date
        })
        .collect();
    actions.sort_by(|left, right| {
        left.date()
            .cmp(&right.date())
            .then(left.canonical_rank().cmp(&right.canonical_rank()))
            .then(left.source_id().cmp(right.source_id()))
    });
    let mut paid = contract
        .event_book
        .events
        .iter()
        .filter(|event| {
            event.date > contract.valuation_date
                && event.date <= date
                && matches!(
                    event.kind,
                    EventKind::Coupon | EventKind::Redemption | EventKind::Default
                )
        })
        .filter(|event| {
            // Partial-redemption event cash is recomputed below against the
            // merged principal ledger.  Other redemption events (notably final
            // maturity redemption) retain their resolved cash amount.
            !actions.iter().any(|action| {
                let CorporateAction::PartialRedemption { source_id, .. } = action else {
                    return false;
                };
                let adjusted = contract
                    .calendar
                    .adjust(action.date(), BusinessDayConvention::Following)
                    .ok();
                event.source_id == *source_id
                    && (event.date == action.date() || adjusted.is_some_and(|d| event.date == d))
                    && matches!(event.kind, EventKind::Redemption)
            })
        })
        .map(|event| event.cash_amount)
        .sum::<f64>();
    if !paid.is_finite() {
        return Err(CbPricingError::InvalidRequest(
            "nonfinite lifecycle cash ledger".into(),
        ));
    }
    let mut seen = std::collections::BTreeSet::new();
    let mut principal = contract.state.outstanding_principal;
    for action in actions {
        let CorporateAction::PartialRedemption {
            fraction,
            source_id,
            ..
        } = action
        else {
            continue;
        };
        if !fraction.is_finite() || *fraction <= 0.0 || *fraction > 1.0 {
            return Err(CbPricingError::InvalidRequest(
                "invalid partial-redemption fraction in history".into(),
            ));
        }
        if !seen.insert((source_id.clone(), action.date())) {
            continue;
        }
        paid += principal * *fraction;
        if !paid.is_finite() {
            return Err(CbPricingError::InvalidRequest(
                "nonfinite lifecycle cash ledger".into(),
            ));
        }
        principal *= 1.0 - *fraction;
        if !principal.is_finite() || principal < 0.0 {
            return Err(CbPricingError::InvalidRequest(
                "invalid lifecycle principal ledger".into(),
            ));
        }
    }
    Ok(paid)
}
fn shift_contract_with_reference(
    contract: &ResolvedConvertibleBond,
    shift_days: i32,
    mut cum_action_spot: Option<f64>,
    require_observation_history: bool,
) -> Result<ResolvedConvertibleBond, CbPricingError> {
    if shift_days < 0 {
        return Err(CbPricingError::InvalidRequest(
            "backward lifecycle roll requires history".into(),
        ));
    }
    let target = contract.valuation_date.add_days(shift_days);
    let clauses = &contract.spec.spec;
    if require_observation_history
        && shift_days > 0
        && (clauses.issuer_calls.iter().any(|c| c.trigger.is_some())
            || clauses.holder_puts.iter().any(|p| p.trigger.is_some())
            || clauses.resets.iter().any(|r| r.trigger.is_some()))
        && contract.future_exchange_dates.iter().any(|d| *d <= target)
    {
        return Err(CbPricingError::UnsupportedClause("rolling lifecycle horizon requires observations/elections; use supplied historical replay".into()));
    }
    let valuation_date = contract.valuation_date.add_days(shift_days);
    let event_indices = contract
        .event_indices
        .iter()
        .filter(|index| index.date > valuation_date)
        .copied()
        .collect::<Vec<_>>();
    let event_dates = event_indices
        .iter()
        .map(|index| index.date)
        .collect::<Vec<_>>();
    let day_counter = DayCounter::Act365Fixed;
    let times = event_dates
        .iter()
        .map(|date| {
            day_counter
                .year_fraction(valuation_date, *date, None, None)
                .max(0.0)
        })
        .collect::<Vec<_>>();
    let mut payment_dates = Vec::with_capacity(contract.payment_dates.len());
    let mut payment_times = Vec::with_capacity(contract.payment_dates.len());
    let mut coupon_amounts = Vec::with_capacity(contract.payment_dates.len());
    let mut outstanding_principal = Vec::with_capacity(contract.payment_dates.len());
    for (index, date) in contract.payment_dates.iter().copied().enumerate() {
        if date <= valuation_date {
            continue;
        }
        payment_dates.push(date);
        payment_times.push(
            day_counter
                .year_fraction(valuation_date, date, None, None)
                .max(0.0),
        );
        coupon_amounts.push(contract.coupon_amounts[index]);
        outstanding_principal.push(contract.outstanding_principal[index]);
    }
    let conversion_available = event_dates
        .iter()
        .map(|date| contract.conversion_is_available(*date))
        .collect::<Vec<_>>();
    let mut shifted_state = contract.state.clone();
    for event in contract
        .event_book
        .events
        .iter()
        .filter(|event| event.date > contract.valuation_date && event.date <= valuation_date)
    {
        match &event.kind {
            EventKind::CorporateAction(action) => match action {
                CorporateAction::PartialRedemption { fraction, .. } => {
                    shifted_state.outstanding_principal *= (1.0 - fraction).max(0.0);
                    shifted_state.conversion_ratio *= (1.0 - fraction).max(0.0);
                }
                _ => {
                    crate::state::try_apply_corporate_action_to_terms(
                        &contract.spec,
                        &mut shifted_state.conversion_price,
                        &mut shifted_state.conversion_ratio,
                        action,
                        cum_action_spot,
                    )
                    .map_err(|e| CbPricingError::InvalidRequest(e.to_string()))?;
                    cum_action_spot = cum_action_spot
                        .map(|spot| crate::resolve::corporate_action_spot(spot, action));
                }
            },
            EventKind::Dividend => {
                if let Some(action) = contract
                    .spec
                    .spec
                    .corporate_actions
                    .iter()
                    .find(|action| action.source_id() == event.source_id)
                {
                    crate::state::try_apply_corporate_action_to_terms(
                        &contract.spec,
                        &mut shifted_state.conversion_price,
                        &mut shifted_state.conversion_ratio,
                        action,
                        cum_action_spot,
                    )
                    .map_err(|e| CbPricingError::InvalidRequest(e.to_string()))?;
                    cum_action_spot = cum_action_spot
                        .map(|spot| crate::resolve::corporate_action_spot(spot, action));
                }
            }
            EventKind::Redemption => {
                if let Some(CorporateAction::PartialRedemption { fraction, .. }) = contract
                    .spec
                    .spec
                    .corporate_actions
                    .iter()
                    .find(|action| action.source_id() == event.source_id)
                {
                    shifted_state.outstanding_principal *= (1.0 - fraction).max(0.0);
                    shifted_state.conversion_ratio *= (1.0 - fraction).max(0.0);
                }
            }
            EventKind::Reset { price, trigger, .. } if trigger.is_none() => {
                let new_price = shifted_state.conversion_price.min(*price).max(1e-12);
                shifted_state.conversion_ratio *= shifted_state.conversion_price / new_price;
                shifted_state.conversion_price = new_price;
            }
            _ => {}
        }
    }
    shifted_state.in_call_waiver = contract.spec.spec.issuer_calls.iter().any(|call| {
        call.call_waivers
            .iter()
            .any(|window| valuation_date >= window.start_date && valuation_date <= window.end_date)
    });
    Ok(ResolvedConvertibleBond {
        spec: contract.spec.clone(),
        calendar: contract.calendar.clone(),
        valuation_date,
        future_exchange_dates: contract
            .future_exchange_dates
            .iter()
            .copied()
            .filter(|date| *date > valuation_date)
            .collect(),
        payment_dates,
        payment_times,
        coupon_amounts,
        outstanding_principal,
        conversion_available,
        coupons: contract.coupons.clone(),
        event_book: contract.event_book.clone(),
        event_grid: ResolvedEventGrid {
            times,
            dates: event_dates,
            indices: event_indices.clone(),
        },
        event_indices,
        exercise_schedules: contract.exercise_schedules.clone(),
        state: shifted_state,
        trigger_audit: contract.trigger_audit.clone(),
        capability_status: contract.capability_status.clone(),
    })
}

fn shift_market(
    market: &ConvertibleMarketSnapshot,
    shift_days: i32,
    shift_years: f64,
) -> Result<ConvertibleMarketSnapshot, CbPricingError> {
    let reference_date = market.valuation_date.add_days(shift_days);
    let anchor_discount = market.discount_factor(shift_years);
    if !anchor_discount.is_finite() || anchor_discount <= 0.0 {
        return Err(CbPricingError::Market(
            crate::errors::CbMarketError::InvalidMarketInput(
                "theta discount anchor is outside its domain".into(),
            ),
        ));
    }
    let mut discount_times = Vec::new();
    let mut discount_values = Vec::new();
    for (time, discount) in market
        .discount_curve
        .times
        .iter()
        .copied()
        .zip(market.discount_curve.discounts.iter().copied())
    {
        if time > shift_years {
            discount_times.push(time - shift_years);
            discount_values.push(discount / anchor_discount);
        }
    }
    if discount_times.is_empty() {
        discount_times.push(1.0 / 365.0);
        discount_values.push(market.discount_factor(shift_years + 1.0 / 365.0) / anchor_discount);
    }
    let discount_curve = DiscountCurve::try_new(reference_date, discount_times, discount_values)
        .map_err(|error| {
            CbPricingError::Market(crate::errors::CbMarketError::InvalidMarketInput(format!(
                "theta discount curve: {error}"
            )))
        })?;
    let credit_curve = if let Some(curve) = market.credit_curve.as_ref() {
        let mut times = Vec::new();
        let mut rates = Vec::new();
        for (time, rate) in curve
            .pillar_times
            .iter()
            .copied()
            .zip(curve.hazard_rates.iter().copied())
        {
            if time > shift_years {
                times.push(time - shift_years);
                rates.push(rate);
            }
        }
        if times.is_empty() {
            times.push(1.0 / 365.0);
            rates.push(curve.hazard_rates.last().copied().unwrap_or(0.0));
        }
        Some(SurvivalProbabilityCurve::new(reference_date, times, rates))
    } else {
        None
    };
    let borrow_curve = market
        .borrow_curve
        .as_ref()
        .map(|curve| {
            let origin_rate = market.borrow_rate(shift_years)?;
            let mut times = vec![0.0];
            let mut values = vec![origin_rate];
            for (time, value) in curve
                .times
                .iter()
                .copied()
                .zip(curve.values.iter().copied())
            {
                if time > shift_years {
                    times.push(time - shift_years);
                    values.push(value);
                }
            }
            Ok::<_, CbMarketError>(CurveSnapshot {
                times,
                values,
                extrapolation: curve.extrapolation,
            })
        })
        .transpose()?;
    let equity_surface = market
        .equity_surface
        .as_ref()
        .map(|surface| EquityVolSnapshot {
            valuation_date: reference_date,
            spot: surface.spot,
            flat_volatility: surface.flat_volatility,
            min_time: (surface.min_time - shift_years).max(0.0),
            max_time: (surface.max_time - shift_years).max(0.0),
        });
    Ok(ConvertibleMarketSnapshot {
        valuation_date: reference_date,
        venue: market.venue,
        currency: market.currency.clone(),
        discount_curve,
        credit_curve,
        credit_recovery: market.credit_recovery,
        equity_surface,
        equity_smile: market.equity_smile.clone(),
        spot: market.spot,
        dividends: market
            .dividends
            .iter()
            .filter(|dividend| dividend.date > reference_date)
            .cloned()
            .collect(),
        borrow_curve,
        liquidity: market.liquidity.clone(),
        cross_currency: market.cross_currency,
    })
}

/// Position-level inputs used by the constrained stock and index hedge
/// optimizer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CbPortfolioPositionSpec {
    pub id: String,
    pub units: f64,
    pub unit_dirty_price: f64,
    pub underlying_spot: f64,
    pub unit_share_delta: f64,
    pub unit_share_gamma: f64,
    pub unit_vega: f64,
    pub unit_dv01: f64,
    pub unit_cs01: f64,
    pub unit_theta_1d: f64,
    pub equity_beta: f64,
    pub idiosyncratic_vol: f64,
    pub max_shortable_shares: f64,
}

/// Executed stock-hedge quantities and the residual position left for an index
/// futures hedge.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CbPortfolioPositionHedge {
    pub id: String,
    pub target_hedge_shares: f64,
    pub executed_short_shares: f64,
    pub unhedged_cash_delta: f64,
    pub unhedged_beta_adjusted_cash_delta: f64,
}

/// Aggregated portfolio risk and constrained hedge report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CbPortfolioRiskAndHedgeReport {
    pub portfolio_market_value: f64,
    pub gross_cash_delta: f64,
    pub gross_beta_adjusted_cash_delta: f64,
    pub net_cash_delta_after_stock_hedge: f64,
    pub residual_index_hedge_notional: f64,
    pub residual_index_contracts: f64,
    pub portfolio_cash_gamma_1pct: f64,
    pub portfolio_vega_1vol_pt: f64,
    pub portfolio_dv01_1bp: f64,
    pub portfolio_cs01_1bp: f64,
    pub portfolio_theta_1d: f64,
    pub unhedged_1d_var_99: f64,
    pub hedged_1d_var_99: f64,
    pub position_hedges: Vec<CbPortfolioPositionHedge>,
}

/// Aggregate convertible-bond sensitivities and solve the borrow-constrained
/// stock plus index-futures hedge in one deterministic pass.
pub fn evaluate_cb_portfolio_risk_and_hedge(
    positions: &[CbPortfolioPositionSpec],
    index_level: f64,
    index_contract_multiplier: f64,
    index_annual_vol: f64,
) -> Result<CbPortfolioRiskAndHedgeReport, CbPricingError> {
    if positions.is_empty()
        || !index_level.is_finite()
        || index_level <= 0.0
        || !index_contract_multiplier.is_finite()
        || index_contract_multiplier <= 0.0
        || !index_annual_vol.is_finite()
        || index_annual_vol < 0.0
    {
        return Err(CbPricingError::InvalidRequest(
            "portfolio hedge inputs are outside their finite domain".into(),
        ));
    }
    for position in positions {
        let values = [
            position.units,
            position.unit_dirty_price,
            position.underlying_spot,
            position.unit_share_delta,
            position.unit_share_gamma,
            position.unit_vega,
            position.unit_dv01,
            position.unit_cs01,
            position.unit_theta_1d,
            position.equity_beta,
            position.idiosyncratic_vol,
            position.max_shortable_shares,
        ];
        if values.iter().any(|value| !value.is_finite())
            || position.units < 0.0
            || position.unit_dirty_price <= 0.0
            || position.underlying_spot <= 0.0
            || position.idiosyncratic_vol < 0.0
            || position.max_shortable_shares < 0.0
        {
            return Err(CbPricingError::InvalidRequest(
                "portfolio position fields are outside their finite domain".into(),
            ));
        }
    }

    let dt = 1.0 / 252.0;
    let z_99 = 2.326_347_874_040_840_8_f64;
    let mut portfolio_market_value = 0.0;
    let mut gross_cash_delta = 0.0;
    let mut gross_beta_adjusted_cash_delta = 0.0;
    let mut net_cash_delta_after_stock_hedge = 0.0;
    let mut residual_index_hedge_notional = 0.0;
    let mut portfolio_cash_gamma_1pct = 0.0;
    let mut portfolio_vega_1vol_pt = 0.0;
    let mut portfolio_dv01_1bp = 0.0;
    let mut portfolio_cs01_1bp = 0.0;
    let mut portfolio_theta_1d = 0.0;
    let mut unhedged_var_variance = 0.0;
    let mut hedged_var_variance = 0.0;
    let mut position_hedges = Vec::with_capacity(positions.len());

    for position in positions {
        let gross_pos_cash_delta =
            position.units * position.unit_share_delta * position.underlying_spot;
        let target_hedge_shares = (position.units * position.unit_share_delta).max(0.0);
        let executed_short_shares = target_hedge_shares.min(position.max_shortable_shares);
        let unhedged_cash_delta =
            gross_pos_cash_delta - executed_short_shares * position.underlying_spot;
        let unhedged_beta_adjusted_cash_delta = unhedged_cash_delta * position.equity_beta;

        portfolio_market_value += position.units * position.unit_dirty_price;
        gross_cash_delta += gross_pos_cash_delta;
        gross_beta_adjusted_cash_delta += gross_pos_cash_delta * position.equity_beta;
        net_cash_delta_after_stock_hedge += unhedged_cash_delta;
        residual_index_hedge_notional -= unhedged_beta_adjusted_cash_delta;
        portfolio_cash_gamma_1pct += 0.5
            * position.units
            * position.unit_share_gamma
            * (0.01 * position.underlying_spot).powi(2);
        portfolio_vega_1vol_pt += position.units * position.unit_vega * 0.01;
        portfolio_dv01_1bp += position.units * position.unit_dv01;
        portfolio_cs01_1bp += position.units * position.unit_cs01;
        portfolio_theta_1d += position.units * position.unit_theta_1d;
        unhedged_var_variance += (gross_pos_cash_delta * position.idiosyncratic_vol).powi(2) * dt;
        hedged_var_variance += (unhedged_cash_delta * position.idiosyncratic_vol).powi(2) * dt;
        position_hedges.push(CbPortfolioPositionHedge {
            id: position.id.clone(),
            target_hedge_shares,
            executed_short_shares,
            unhedged_cash_delta,
            unhedged_beta_adjusted_cash_delta,
        });
    }

    let residual_index_contracts =
        -residual_index_hedge_notional / (index_level * index_contract_multiplier);
    let index_variance = (gross_beta_adjusted_cash_delta * index_annual_vol).powi(2) * dt;
    unhedged_var_variance += index_variance;
    let unhedged_1d_var_99 = z_99 * unhedged_var_variance.max(0.0).sqrt();
    let hedged_1d_var_99 = z_99 * hedged_var_variance.max(0.0).sqrt();
    let report = CbPortfolioRiskAndHedgeReport {
        portfolio_market_value,
        gross_cash_delta,
        gross_beta_adjusted_cash_delta,
        net_cash_delta_after_stock_hedge,
        residual_index_hedge_notional,
        residual_index_contracts,
        portfolio_cash_gamma_1pct,
        portfolio_vega_1vol_pt,
        portfolio_dv01_1bp,
        portfolio_cs01_1bp,
        portfolio_theta_1d,
        unhedged_1d_var_99,
        hedged_1d_var_99,
        position_hedges,
    };
    if [
        report.portfolio_market_value,
        report.gross_cash_delta,
        report.gross_beta_adjusted_cash_delta,
        report.net_cash_delta_after_stock_hedge,
        report.residual_index_hedge_notional,
        report.residual_index_contracts,
        report.portfolio_cash_gamma_1pct,
        report.portfolio_vega_1vol_pt,
        report.portfolio_dv01_1bp,
        report.portfolio_cs01_1bp,
        report.portfolio_theta_1d,
        report.unhedged_1d_var_99,
        report.hedged_1d_var_99,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(report)
}

struct LoweredConvertibleMarket {
    spot: f64,
    vol: f64,
    maturity: f64,
    rate: f64,
    div_yield: f64,
    recovery_rate: f64,
}

fn lower_convertible_market(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
) -> Result<LoweredConvertibleMarket, CbPricingError> {
    if market.valuation_date != contract.valuation_date
        || market.venue != contract.spec.spec.venue
        || market.currency != contract.spec.spec.currency
    {
        return Err(CbPricingError::InvalidRequest(
            "market identity must match the resolved contract".into(),
        ));
    }
    let spec = &contract.spec.spec;
    if spec.transfer_restrictions.restricted
        || spec
            .transfer_restrictions
            .conversion_lockup_until
            .is_some_and(|date| date >= contract.valuation_date)
        || spec
            .conversion
            .suspension_windows
            .iter()
            .any(|window| window.end_date >= contract.valuation_date)
    {
        return Err(CbPricingError::UnsupportedClause(
            "fixed-income bridge cannot represent transfer restrictions, lockups or suspensions"
                .into(),
        ));
    }
    if spec.issuer_calls.iter().any(|call| {
        call.hard_protection_until
            .is_some_and(|date| date >= contract.valuation_date)
            || call
                .call_waivers
                .iter()
                .any(|window| window.end_date >= contract.valuation_date)
    }) {
        return Err(CbPricingError::UnsupportedClause(
            "fixed-income bridge cannot represent future call protection or waivers".into(),
        ));
    }
    if spec
        .corporate_actions
        .iter()
        .any(|action| matches!(action, CorporateAction::PartialRedemption { .. }))
        || contract.state.outstanding_principal != spec.face_per_unit
    {
        return Err(CbPricingError::UnsupportedClause(
            "fixed-income bridge cannot represent partial redemptions".into(),
        ));
    }
    let base_sigma = market
        .equity_surface
        .as_ref()
        .ok_or_else(|| {
            CbPricingError::Market(CbMarketError::MissingMarketInput(
                "equity volatility".into(),
            ))
        })?
        .flat_volatility;
    let spot = if market.cross_currency.is_some() {
        market.effective_spot()
    } else {
        market.spot
    };
    let vol = if market.cross_currency.is_some() {
        market.effective_volatility(base_sigma)
    } else {
        base_sigma
    };
    let maturity = contract
        .event_grid
        .times
        .last()
        .copied()
        .unwrap_or_else(|| {
            (contract.spec.spec.maturity_date - contract.valuation_date) as f64 / 365.0
        });
    if !maturity.is_finite() || maturity <= 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "resolved convertible maturity must be finite and positive".into(),
        ));
    }
    let rate = market.instantaneous_rate(0.0, maturity);
    let div_yield = if market.cross_currency.is_some() {
        market.effective_carry_drain(rate, base_sigma)
    } else {
        market.borrow_rate(0.5 * maturity).unwrap_or(0.0)
    };
    let base_recovery = market
        .credit_recovery
        .unwrap_or(contract.spec.spec.default_terms.recovery_rate)
        .clamp(0.0, 1.0);
    let recovery_rate = if contract.spec.spec.credit_support.secured
        || contract.spec.spec.credit_support.guarantor.is_some()
    {
        (base_recovery + 0.25 * (1.0 - base_recovery)).clamp(0.0, 1.0)
    } else {
        base_recovery
    };
    Ok(LoweredConvertibleMarket {
        spot,
        vol,
        maturity,
        rate,
        div_yield,
        recovery_rate,
    })
}

/// Lower a resolved convertible-bond contract and its market observables into
/// the generic fixed-income step-up convertible engine.  This adapter keeps
/// the contract resolver as the single source of truth for dated cashflows
/// while exposing the scalar parameters consumed by the generic AD kernel.
#[allow(clippy::too_many_arguments)]
pub fn to_ql_step_up_convertible_spec(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    dilution: Option<&crate::contract::DilutionTerms>,
    reset_floor_conversion_price: Option<f64>,
    use_goldman_sachs_discounting: bool,
) -> Result<ql_fixed_income::StepUpConvertibleBondSpec<f64>, CbPricingError> {
    market
        .validate_for_pricing()
        .map_err(CbPricingError::Market)?;
    if let Some(terms) = dilution {
        terms.validate()?;
    }
    let LoweredConvertibleMarket {
        spot,
        vol,
        maturity,
        rate,
        div_yield,
        recovery_rate,
    } = lower_convertible_market(contract, market)?;
    let hazard = market.hazard_rate(0.5 * maturity).max(0.0);
    let credit_spread = if recovery_rate < 1.0 - 1e-6 {
        hazard / (1.0 - recovery_rate)
    } else {
        hazard
    };
    let face_value = contract.state.outstanding_principal;
    let conversion_ratio = contract.state.conversion_ratio;

    let mut coupon_times = Vec::new();
    let mut coupon_rates = Vec::new();
    let mut previous_time = 0.0;
    for coupon in &contract.coupons {
        if coupon.payment_date <= contract.valuation_date {
            continue;
        }
        let time = (coupon.payment_date - contract.valuation_date) as f64 / 365.0;
        if !time.is_finite() || time <= previous_time {
            continue;
        }
        let dt_period = (time - previous_time).max(1e-8);
        let cash = coupon.amount.unwrap_or(0.0);
        let annualized_rate = cash / (face_value.max(1e-12) * dt_period);
        coupon_times.push(time);
        coupon_rates.push(annualized_rate);
        previous_time = time;
    }

    let call_price = contract
        .spec
        .spec
        .issuer_calls
        .first()
        .map(|call| call.price);
    let soft_call_trigger_spot = contract.spec.spec.issuer_calls.first().and_then(|call| {
        call.trigger
            .map(|trigger| trigger.threshold * contract.state.conversion_price)
    });
    let put_price = contract.spec.spec.holder_puts.first().map(|put| put.price);
    let put_trigger_spot = contract.spec.spec.holder_puts.first().and_then(|put| {
        put.trigger
            .map(|trigger| trigger.threshold * contract.state.conversion_price)
    });
    let reset_trigger_spot = contract.spec.spec.resets.first().and_then(|reset| {
        reset
            .trigger
            .map(|trigger| trigger.threshold * contract.state.conversion_price)
    });
    let dilution_ratio = dilution.map_or(0.0, |terms| {
        let multiplier = terms
            .effective_ratio_multiplier(conversion_ratio)
            .clamp(1e-6, 1.0);
        (1.0 / multiplier - 1.0).max(0.0)
    });

    Ok(ql_fixed_income::StepUpConvertibleBondSpec {
        spot,
        conversion_ratio,
        face_value,
        coupon_rates,
        coupon_times,
        maturity_redemption_pct: contract.spec.spec.maturity_redemption_pct,
        maturity,
        rate,
        div_yield,
        credit_spread,
        recovery_rate,
        vol,
        call_price,
        soft_call_trigger_spot,
        put_price,
        put_trigger_spot,
        reset_trigger_spot,
        reset_floor_conversion_price,
        dilution_ratio,
        use_goldman_sachs_discounting,
    })
}

/// Lower a resolved contract to the generic Ayache--Forsyth--Vetzal PDE
/// specification.  JDCEV's credit elasticity is represented with the sign
/// convention used by the generic engine (`lambda = lambda_0 exp(-eta x)`).
pub fn to_ql_afv_convertible_spec(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    jdcev: Option<&crate::market::JdcevParams>,
) -> Result<ql_fixed_income::AfvConvertibleBondSpec<f64>, CbPricingError> {
    market
        .validate_for_pricing()
        .map_err(CbPricingError::Market)?;
    if let Some(params) = jdcev {
        params.validate().map_err(CbPricingError::Market)?;
    }
    let LoweredConvertibleMarket {
        spot,
        vol,
        maturity,
        rate,
        div_yield,
        recovery_rate,
    } = lower_convertible_market(contract, market)?;
    let face_value = contract.state.outstanding_principal;
    let total_future_coupon: f64 = contract
        .coupons
        .iter()
        .filter(|coupon| coupon.payment_date > contract.valuation_date)
        .map(|coupon| coupon.amount.unwrap_or(0.0))
        .sum();
    let coupon_rate = total_future_coupon / (face_value * maturity).max(1e-12);
    let base_hazard_rate = market.hazard_rate(0.5 * maturity).max(0.0);
    let hazard_equity_elasticity = jdcev.map_or(0.0, |params| -params.hazard_equity_elasticity);
    Ok(ql_fixed_income::AfvConvertibleBondSpec {
        spot,
        conversion_ratio: contract.state.conversion_ratio,
        face_value,
        coupon_rate,
        maturity,
        rate,
        div_yield,
        vol,
        base_hazard_rate,
        hazard_equity_elasticity,
        equity_loss_on_default_eta: contract.spec.spec.default_terms.equity_loss.clamp(0.0, 1.0),
        bond_recovery_rate: recovery_rate,
        call_price: contract
            .spec
            .spec
            .issuer_calls
            .first()
            .map(|call| call.price),
        soft_call_trigger_spot: contract.spec.spec.issuer_calls.first().and_then(|call| {
            call.trigger
                .map(|trigger| trigger.threshold * contract.state.conversion_price)
        }),
        put_price: contract.spec.spec.holder_puts.first().map(|put| put.price),
    })
}

/// Price a lowered contract with the generic step-up lattice and return its
/// value together with six forward-mode AD sensitivities.
#[allow(clippy::too_many_arguments)]
pub fn price_with_ql_step_up_ad_bridge(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    dilution: Option<&crate::contract::DilutionTerms>,
    reset_floor_conversion_price: Option<f64>,
    use_goldman_sachs_discounting: bool,
    steps: usize,
) -> Result<(ql_fixed_income::StepUpConvertibleValuation<f64>, [f64; 6]), CbPricingError> {
    crate::pide::require_immediate_conversion(contract)?;
    let spec = to_ql_step_up_convertible_spec(
        contract,
        market,
        dilution,
        reset_floor_conversion_price,
        use_goldman_sachs_discounting,
    )?;
    Ok(ql_fixed_income::step_up_convertible_greeks_dual6(
        &spec,
        steps.max(1),
    ))
}

/// Chinese domestic credit-rating buckets used by the JLT migration model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum CreditRatingBucket {
    Aaa = 0,
    AaPlus = 1,
    Aa = 2,
    AaMinus = 3,
    APlus = 4,
    Default = 5,
}

impl CreditRatingBucket {
    pub const ALL: [Self; 6] = [
        Self::Aaa,
        Self::AaPlus,
        Self::Aa,
        Self::AaMinus,
        Self::APlus,
        Self::Default,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Annual rating transition probabilities and state credit spreads for JLT
/// continuous-time conversion and multi-state valuation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RatingMigrationMatrixSpec {
    pub annual_transition_probabilities: [[f64; 6]; 6],
    pub state_credit_spreads_bps: [f64; 5],
    pub initial_rating: CreditRatingBucket,
    pub risk_neutral_drift_multiplier: f64,
}

impl RatingMigrationMatrixSpec {
    pub fn china_ccxi_standard(initial_rating: CreditRatingBucket) -> Self {
        Self {
            annual_transition_probabilities: [
                [0.9450, 0.0420, 0.0090, 0.0025, 0.0010, 0.0005],
                [0.0250, 0.9100, 0.0480, 0.0110, 0.0040, 0.0020],
                [0.0040, 0.0360, 0.8950, 0.0460, 0.0130, 0.0060],
                [0.0010, 0.0080, 0.0410, 0.8650, 0.0650, 0.0200],
                [0.0000, 0.0020, 0.0120, 0.0460, 0.8800, 0.0600],
                [0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 1.0000],
            ],
            state_credit_spreads_bps: [60.0, 110.0, 175.0, 265.0, 420.0],
            initial_rating,
            risk_neutral_drift_multiplier: 1.0,
        }
    }
}

/// Rating-state convertible prices and migration-adjusted valuation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiStateCreditCbReport {
    pub initial_rating: CreditRatingBucket,
    pub state_clean_prices: [f64; 5],
    pub state_dirty_prices: [f64; 5],
    pub horizon_state_probabilities: [f64; 6],
    pub migration_adjusted_dirty_price: f64,
    pub migration_adjusted_clean_price: f64,
    pub static_rating_dirty_price: f64,
    pub rating_migration_pnl_drag: f64,
    pub one_notch_downgrade_pnl: f64,
    pub implied_cumulative_default_probability: f64,
}

fn validate_rating_migration_spec(
    migration_spec: &RatingMigrationMatrixSpec,
) -> Result<(), CbPricingError> {
    if migration_spec.initial_rating == CreditRatingBucket::Default {
        return Err(CbPricingError::InvalidRequest(
            "initial rating cannot be Default".into(),
        ));
    }
    if !migration_spec.risk_neutral_drift_multiplier.is_finite()
        || migration_spec.risk_neutral_drift_multiplier <= 0.0
    {
        return Err(CbPricingError::InvalidRequest(
            "risk-neutral drift multiplier must be finite and positive".into(),
        ));
    }
    if migration_spec
        .state_credit_spreads_bps
        .iter()
        .any(|spread| !spread.is_finite() || *spread < 0.0)
        || migration_spec
            .state_credit_spreads_bps
            .windows(2)
            .any(|window| window[1] < window[0])
    {
        return Err(CbPricingError::InvalidRequest(
            "state credit spreads must be finite, non-negative, and ordered".into(),
        ));
    }
    for (row_index, row) in migration_spec
        .annual_transition_probabilities
        .iter()
        .enumerate()
    {
        if row
            .iter()
            .any(|probability| !probability.is_finite() || *probability < 0.0 || *probability > 1.0)
        {
            return Err(CbPricingError::InvalidRequest(
                "annual transition probabilities must lie in [0, 1]".into(),
            ));
        }
        let row_sum = row.iter().sum::<f64>();
        if !row_sum.is_finite() || (row_sum - 1.0).abs() > 1e-6 {
            return Err(CbPricingError::InvalidRequest(
                "annual transition rows must sum to one".into(),
            ));
        }
        if row_index == CreditRatingBucket::Default.index()
            && row[CreditRatingBucket::Default.index()] < 1.0 - 1e-9
        {
            return Err(CbPricingError::InvalidRequest(
                "Default transition row must be absorbing".into(),
            ));
        }
    }
    Ok(())
}

/// Price a convertible across JLT credit-rating states and apply the
/// continuous-time rating migration distribution over its resolved horizon.
pub fn price_jlt_rating_migration_cb(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    request: &CbPricingRequest,
    migration_spec: &RatingMigrationMatrixSpec,
) -> Result<MultiStateCreditCbReport, CbPricingError> {
    crate::pide::require_immediate_conversion(contract)?;
    market.validate_for_pricing()?;
    validate_rating_migration_spec(migration_spec)?;
    let maturity = contract.event_grid.times.last().copied().ok_or_else(|| {
        CbPricingError::InvalidRequest("resolved convertible has no maturity horizon".into())
    })?;
    if !maturity.is_finite() || maturity <= 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "resolved convertible maturity must be finite and positive".into(),
        ));
    }

    let mut generator = [[0.0_f64; 6]; 6];
    for i in 0..5 {
        let diagonal = migration_spec.annual_transition_probabilities[i][i];
        if diagonal < 1.0 {
            let scale = migration_spec.risk_neutral_drift_multiplier * (-diagonal.max(1e-6).ln());
            let denominator = (1.0 - diagonal).max(1e-12);
            let mut off_diagonal_sum = 0.0;
            for j in 0..6 {
                if j == i {
                    continue;
                }
                let value =
                    scale * migration_spec.annual_transition_probabilities[i][j] / denominator;
                generator[i][j] = value;
                off_diagonal_sum += value;
            }
            generator[i][i] = -off_diagonal_sum;
        }
    }
    let minimum_diagonal = (0..6)
        .map(|index| generator[index][index])
        .fold(0.0_f64, f64::min);
    let base_steps = (52.0 * maturity).ceil().max(32.0);
    if !base_steps.is_finite() || base_steps > usize::MAX as f64 {
        return Err(CbPricingError::ResourceLimit(
            "rating migration horizon has too many integration steps".into(),
        ));
    }
    let mut steps = base_steps as usize;
    const MAX_MIGRATION_STEPS: usize = 5_000_000;
    if steps > MAX_MIGRATION_STEPS {
        return Err(CbPricingError::ResourceLimit(
            "rating migration horizon exceeds the explicit step budget".into(),
        ));
    }
    while 1.0 + maturity / steps as f64 * minimum_diagonal < 0.5 {
        let next = steps.saturating_mul(2);
        if next == steps || next > MAX_MIGRATION_STEPS {
            return Err(CbPricingError::ResourceLimit(
                "rating migration step refinement overflowed".into(),
            ));
        }
        steps = next;
    }
    let dt = maturity / steps as f64;
    let mut probabilities = [0.0_f64; 6];
    probabilities[migration_spec.initial_rating.index()] = 1.0;
    for _ in 0..steps {
        let mut next = [0.0_f64; 6];
        for j in 0..6 {
            for i in 0..6 {
                let transition = if i == j {
                    1.0 + dt * generator[i][i]
                } else {
                    dt * generator[i][j]
                };
                next[j] += probabilities[i] * transition;
            }
        }
        probabilities = next;
    }
    for probability in &mut probabilities {
        if *probability < 0.0 && *probability > -1e-14 {
            *probability = 0.0;
        }
    }
    let probability_sum = probabilities.iter().sum::<f64>();
    if !probability_sum.is_finite() || probability_sum <= 0.0 {
        return Err(CbPricingError::NonFiniteResult);
    }
    for probability in &mut probabilities {
        *probability /= probability_sum;
    }

    let recovery = market
        .credit_recovery
        .unwrap_or(contract.spec.spec.default_terms.recovery_rate)
        .clamp(0.0, 0.95);
    if !recovery.is_finite() {
        return Err(CbPricingError::InvalidRequest(
            "credit recovery must be finite".into(),
        ));
    }
    let loss_given_default = (1.0 - recovery).max(0.05);
    let mut state_dirty_prices = [0.0_f64; 5];
    let mut state_clean_prices = [0.0_f64; 5];
    let accrued_interest_cash = per_100_to_cash(contract, accrued_interest_per_100(contract));
    let mut fast_request = *request;
    fast_request.risk.include_greeks = false;
    for state in 0..5 {
        let hazard = (migration_spec.state_credit_spreads_bps[state] * 1e-4) / loss_given_default;
        let credit_curve =
            SurvivalProbabilityCurve::try_new(market.valuation_date, vec![maturity], vec![hazard])
                .map_err(|_| {
                    CbPricingError::Market(CbMarketError::InvalidMarketInput(
                        "rating-state hazard curve is invalid".into(),
                    ))
                })?;
        let mut state_market = market.clone();
        state_market.credit_curve = Some(credit_curve);
        let report = try_price_cb(contract, &state_market, &fast_request)?;
        state_dirty_prices[state] = report.model_price;
        state_clean_prices[state] = report.model_price - accrued_interest_cash;
    }

    let initial_index = migration_spec.initial_rating.index();
    let static_rating_dirty_price = state_dirty_prices[initial_index];
    let non_default_probability = probabilities[..5].iter().sum::<f64>();
    let non_default_value = probabilities[..5]
        .iter()
        .enumerate()
        .map(|(state, probability)| {
            probability / non_default_probability.max(1e-12) * state_dirty_prices[state]
        })
        .sum::<f64>();
    let initial_hazard =
        (migration_spec.state_credit_spreads_bps[initial_index] * 1e-4) / loss_given_default;
    let static_default_probability = 1.0 - (-initial_hazard * maturity).exp();
    let recovery_value = contract.state.outstanding_principal
        * (1.0 - loss_given_default)
        * market.discount_factor(maturity);
    let migration_adjusted_dirty_price = non_default_value
        + (probabilities[CreditRatingBucket::Default.index()] - static_default_probability)
            * (recovery_value - non_default_value);
    let migration_adjusted_clean_price = migration_adjusted_dirty_price - accrued_interest_cash;
    let rating_migration_pnl_drag = migration_adjusted_dirty_price - static_rating_dirty_price;
    let one_notch_downgrade_pnl = state_dirty_prices
        [(initial_index + 1).min(CreditRatingBucket::APlus.index())]
        - state_dirty_prices[initial_index];
    let outputs = [
        migration_adjusted_dirty_price,
        migration_adjusted_clean_price,
        static_rating_dirty_price,
        rating_migration_pnl_drag,
        one_notch_downgrade_pnl,
        probabilities[CreditRatingBucket::Default.index()],
    ];
    if state_dirty_prices
        .iter()
        .chain(state_clean_prices.iter())
        .chain(outputs.iter())
        .any(|value| !value.is_finite())
    {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(MultiStateCreditCbReport {
        initial_rating: migration_spec.initial_rating,
        state_clean_prices,
        state_dirty_prices,
        horizon_state_probabilities: probabilities,
        migration_adjusted_dirty_price,
        migration_adjusted_clean_price,
        static_rating_dirty_price,
        rating_migration_pnl_drag,
        one_notch_downgrade_pnl,
        implied_cumulative_default_probability: probabilities[CreditRatingBucket::Default.index()],
    })
}

/// Capital-structure hedge equations solved for stock and CDS protection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CapitalStructureHedgeMode {
    DeltaAndCs01Neutral,
    DeltaAndJumpToDefaultNeutral,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CapitalStructureArbSpec {
    pub cb_notional_units: f64,
    pub cds_running_spread_bps: f64,
    /// CDS risky annuity per unit spread (not per basis point).
    pub cds_risky_pv01: f64,
    pub cds_recovery_rate: f64,
    pub equity_credit_elasticity: f64,
    pub funding_rate_annual: f64,
    pub mode: CapitalStructureHedgeMode,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CapitalStructureArbReport {
    pub cb_dirty_price: f64,
    pub cb_spot_delta_per_unit: f64,
    /// CB dV/dh, where h is the hazard rate.
    pub cb_credit_cs01_per_unit: f64,
    pub cb_total_equity_delta_per_unit: f64,
    pub cb_jump_to_default_loss_per_unit: f64,
    pub short_equity_shares: f64,
    pub cds_protection_notional: f64,
    pub residual_spot_delta: f64,
    /// Residual credit Jacobian dPnL/dh after CDS protection.
    pub residual_credit_cs01: f64,
    pub residual_jump_to_default: f64,
    pub annualized_net_carry_pnl: f64,
    pub annualized_gamma_breakeven_move: f64,
}

/// Solve the two capital-structure hedge equations for a convertible position.
pub fn evaluate_capital_structure_arbitrage_hedge(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    request: &CbPricingRequest,
    arb_spec: &CapitalStructureArbSpec,
) -> Result<CapitalStructureArbReport, CbPricingError> {
    let finite = [
        arb_spec.cb_notional_units,
        arb_spec.cds_running_spread_bps,
        arb_spec.cds_risky_pv01,
        arb_spec.cds_recovery_rate,
        arb_spec.equity_credit_elasticity,
        arb_spec.funding_rate_annual,
    ]
    .iter()
    .all(|value| value.is_finite());
    if !finite
        || arb_spec.cb_notional_units <= 0.0
        || arb_spec.cds_running_spread_bps <= 0.0
        || arb_spec.cds_risky_pv01 <= 0.0
        || !(0.0..1.0).contains(&arb_spec.cds_recovery_rate)
        || arb_spec.equity_credit_elasticity < 0.0
    {
        return Err(CbPricingError::InvalidRequest(
            "capital-structure hedge inputs are outside their finite domain".into(),
        ));
    }

    let mut request_with_greeks = *request;
    request_with_greeks.risk.include_greeks = true;
    let (base_report, extended) =
        price_and_extended_cb_greeks(contract, market, &request_with_greeks)?;
    let cb_dirty_price = base_report.model_price;
    let cb_spot_delta_per_unit = extended.base.delta;
    let cb_credit_cs01_per_unit = extended.base.cs01;
    let spot = market.effective_spot();
    if !spot.is_finite() || spot <= 0.0 {
        return Err(CbPricingError::Market(CbMarketError::InvalidMarketInput(
            "effective spot must be finite and positive".into(),
        )));
    }
    let spread_bps = arb_spec.cds_running_spread_bps;
    let cds_loss_given_default = 1.0 - arb_spec.cds_recovery_rate;
    // `cs01` is dV/dh, while equity-credit elasticity is quoted in bps per
    // share.  Convert the quoted spread slope to a hazard slope with
    // ds/dh = (1-R) and 1 bp = 1e-4 before applying the CB sensitivity.
    let spread_sensitivity_bps = -arb_spec.equity_credit_elasticity * spread_bps / spot;
    let hazard_sensitivity = spread_sensitivity_bps * 1e-4 / cds_loss_given_default;
    let cb_total_equity_delta_per_unit =
        cb_spot_delta_per_unit + cb_credit_cs01_per_unit * hazard_sensitivity;
    let recovery_cb = market
        .credit_recovery
        .unwrap_or(contract.spec.spec.default_terms.recovery_rate)
        .clamp(0.0, 0.95);
    let equity_loss = contract
        .spec
        .spec
        .default_terms
        .equity_loss
        .clamp(0.01, 1.0);
    let cb_jump_to_default_loss_per_unit =
        recovery_cb * contract.state.outstanding_principal - cb_dirty_price;
    let units = arb_spec.cb_notional_units;
    let (short_equity_shares, cds_protection_notional) = match arb_spec.mode {
        CapitalStructureHedgeMode::DeltaAndCs01Neutral => {
            // A one-unit hazard move implies a quoted spread move of
            // (1-R), so the CDS value Jacobian is A * (1-R).
            let cds = (-units * cb_credit_cs01_per_unit)
                / (cds_loss_given_default * arb_spec.cds_risky_pv01);
            (units * cb_spot_delta_per_unit, cds)
        }
        CapitalStructureHedgeMode::DeltaAndJumpToDefaultNeutral => {
            let e = equity_loss * spot;
            let alpha = 1e-4 * arb_spec.cds_risky_pv01 * spread_sensitivity_bps;
            let denominator = cds_loss_given_default + e * alpha;
            if denominator.abs() <= 1e-10 * (cds_loss_given_default.abs() + (e * alpha).abs()) {
                return Err(CbPricingError::Solver(
                    "singular delta/default hedge system".into(),
                ));
            }
            let cds = -units
                * (cb_jump_to_default_loss_per_unit + e * cb_total_equity_delta_per_unit)
                / denominator;
            let shares = units * cb_total_equity_delta_per_unit + alpha * cds;
            (shares, cds)
        }
    };

    let residual_credit_cs01 = units * cb_credit_cs01_per_unit
        + cds_loss_given_default * arb_spec.cds_risky_pv01 * cds_protection_notional;
    let cds_spot_delta =
        1e-4 * arb_spec.cds_risky_pv01 * cds_protection_notional * spread_sensitivity_bps;
    let residual_spot_delta =
        units * cb_total_equity_delta_per_unit - short_equity_shares + cds_spot_delta;
    let residual_jump_to_default = units * cb_jump_to_default_loss_per_unit
        + short_equity_shares * equity_loss * spot
        + cds_loss_given_default * cds_protection_notional;

    let maturity = contract
        .event_grid
        .times
        .last()
        .copied()
        .unwrap_or(1.0)
        .max(1e-12);
    let coupon_carry = contract
        .event_book
        .events
        .iter()
        .filter(|event| matches!(event.kind, EventKind::Coupon) && event.cash_amount.is_finite())
        .map(|event| event.cash_amount.max(0.0))
        .sum::<f64>()
        / maturity;
    let borrow_rate = market.borrow_rate(1.0).unwrap_or(0.0).max(0.0);
    let dividend_per_year = market
        .dividends
        .iter()
        .filter(|dividend| dividend.date > contract.valuation_date)
        .map(|dividend| dividend.amount.max(0.0))
        .sum::<f64>()
        / maturity;
    let equity_carry_rate = borrow_rate + dividend_per_year / spot;
    let annualized_net_carry_pnl = units * coupon_carry
        - units * cb_dirty_price * arb_spec.funding_rate_annual
        - short_equity_shares * spot * equity_carry_rate
        - cds_protection_notional * spread_bps * 1e-4;
    let gamma = extended.base.gamma.max(1e-12);
    let annualized_gamma_breakeven_move =
        (2.0 * (-annualized_net_carry_pnl).max(0.0) / (units * gamma)).sqrt();
    let outputs = [
        cb_dirty_price,
        cb_spot_delta_per_unit,
        cb_credit_cs01_per_unit,
        cb_total_equity_delta_per_unit,
        cb_jump_to_default_loss_per_unit,
        short_equity_shares,
        cds_protection_notional,
        residual_spot_delta,
        residual_credit_cs01,
        residual_jump_to_default,
        annualized_net_carry_pnl,
        annualized_gamma_breakeven_move,
    ];
    if outputs.iter().any(|value| !value.is_finite()) {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(CapitalStructureArbReport {
        cb_dirty_price,
        cb_spot_delta_per_unit,
        cb_credit_cs01_per_unit,
        cb_total_equity_delta_per_unit,
        cb_jump_to_default_loss_per_unit,
        short_equity_shares,
        cds_protection_notional,
        residual_spot_delta,
        residual_credit_cs01,
        residual_jump_to_default,
        annualized_net_carry_pnl,
        annualized_gamma_breakeven_move,
    })
}

/// Convertible asset-swap/ASCOT term-sheet inputs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AscotTermSheetSpec {
    pub cb_market_dirty_price: f64,
    pub asset_swap_spread_bps: f64,
    pub equity_buyer_funding_spread_bps: f64,
    pub recall_penalty_amortization_power: f64,
    pub american_exercise_steps: usize,
}

/// Credit-strip, recall-option, and spread-duration analytics for an ASCOT.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AscotCashflowScheduleReport {
    pub credit_strip_dirty_value: f64,
    pub par_asset_swap_upfront_payment: f64,
    pub initial_recall_strike_price: f64,
    pub intrinsic_ascot_option_value: f64,
    pub model_ascot_american_option_value: f64,
    pub ascot_time_value_over_intrinsic: f64,
    pub implied_breakeven_asset_swap_spread_bps: f64,
    pub credit_buyer_spread_dv01: f64,
    pub ascot_option_delta_per_unit: f64,
    pub ascot_effective_leverage_multiple: f64,
}

/// Price a convertible asset-swap credit strip and its American recall option
/// on a recombining equity tree.
pub fn price_convertible_asset_swap_schedule(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    spec: &AscotTermSheetSpec,
) -> Result<AscotCashflowScheduleReport, CbPricingError> {
    market
        .validate_for_pricing()
        .map_err(CbPricingError::Market)?;
    let spec_values = [
        spec.cb_market_dirty_price,
        spec.asset_swap_spread_bps,
        spec.equity_buyer_funding_spread_bps,
        spec.recall_penalty_amortization_power,
    ];
    if spec_values.iter().any(|value| !value.is_finite())
        || spec.cb_market_dirty_price <= 0.0
        || spec.asset_swap_spread_bps <= -500.0
        || spec.asset_swap_spread_bps > 5_000.0
        || spec.equity_buyer_funding_spread_bps < -500.0
        || spec.equity_buyer_funding_spread_bps > 5_000.0
        || !(0.25..=5.0).contains(&spec.recall_penalty_amortization_power)
        || !(8..=512).contains(&spec.american_exercise_steps)
    {
        return Err(CbPricingError::InvalidRequest(
            "ASCOT term-sheet inputs are outside their finite domain".into(),
        ));
    }

    let face_per_unit = contract.spec.spec.face_per_unit;
    // Resolved event amounts and the outstanding principal are already in
    // contract-currency units.  In particular, after a historical partial
    // redemption the ASCOT is written on the remaining notional, not on the
    // original face (and certainly not on the larger of the two).
    let face = contract.state.outstanding_principal;
    if !face.is_finite() || face <= 0.0 || !face_per_unit.is_finite() || face_per_unit <= 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "contract face must be finite and positive".into(),
        ));
    }
    let mut cashflows = Vec::new();
    for event in &contract.event_book.events {
        if event.date <= contract.valuation_date
            || !matches!(event.kind, EventKind::Coupon | EventKind::Redemption)
        {
            continue;
        }
        let time = contract
            .event_grid
            .dates
            .iter()
            .zip(contract.event_grid.times.iter())
            .find(|(date, _)| **date == event.date)
            .map(|(_, time)| *time)
            .unwrap_or_else(|| (event.date - contract.valuation_date) as f64 / 365.0);
        // `resolve_contract` has already applied the post-redemption
        // principal schedule to every event.  Scaling once more here used to
        // replay amortisation and distorted both the strip and the option.
        let cash = event.cash_amount;
        if !time.is_finite() || time <= 0.0 || !cash.is_finite() {
            return Err(CbPricingError::InvalidRequest(
                "future bond cashflows must be finite and positive-dated".into(),
            ));
        }
        let discount = market.discount_factor(time);
        if !discount.is_finite() || discount <= 0.0 {
            return Err(CbPricingError::Market(CbMarketError::InvalidMarketInput(
                "cashflow discount factor must be finite and positive".into(),
            )));
        }
        cashflows.push((time, cash, discount));
    }
    if cashflows.is_empty() {
        return Err(CbPricingError::InvalidRequest(
            "ASCOT requires at least one future coupon or redemption cashflow".into(),
        ));
    }
    let maturity = cashflows
        .iter()
        .map(|(time, _, _)| *time)
        .max_by(f64::total_cmp)
        .unwrap_or(0.0);
    if !maturity.is_finite() || maturity <= 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "ASCOT cashflow maturity must be finite and positive".into(),
        ));
    }

    let credit_strip_pv = |spread_bps: f64| -> f64 {
        cashflows
            .iter()
            .map(|(time, cash, discount)| cash * discount * (-1e-4 * spread_bps * *time).exp())
            .sum::<f64>()
    };
    let credit_strip_dirty_value = credit_strip_pv(spec.asset_swap_spread_bps);
    if !credit_strip_dirty_value.is_finite() || credit_strip_dirty_value <= 0.0 {
        return Err(CbPricingError::NonFiniteResult);
    }
    let par_asset_swap_upfront_payment = spec.cb_market_dirty_price - face;
    let credit_buyer_spread_dv01 = 0.5
        * (credit_strip_pv(spec.asset_swap_spread_bps - 1.0)
            - credit_strip_pv(spec.asset_swap_spread_bps + 1.0));
    let initial_swap_penalty = (face - credit_strip_dirty_value).max(0.0);
    let initial_recall_strike_price = face + initial_swap_penalty;
    let intrinsic_ascot_option_value =
        (spec.cb_market_dirty_price - credit_strip_dirty_value).max(0.0);

    let spot = market.effective_spot();
    if !spot.is_finite() || spot <= 0.0 {
        return Err(CbPricingError::Market(CbMarketError::InvalidMarketInput(
            "effective spot must be finite and positive".into(),
        )));
    }
    let base_sigma = market
        .equity_surface
        .as_ref()
        .map_or(0.0, |surface| surface.flat_volatility);
    let sigma = market.effective_volatility(base_sigma);
    if !sigma.is_finite() || sigma < 0.0 {
        return Err(CbPricingError::Market(CbMarketError::InvalidMarketInput(
            "effective volatility must be finite".into(),
        )));
    }
    let r = market.instantaneous_rate(0.0, maturity);
    let q = market.borrow_rate(0.5 * maturity).unwrap_or(0.0);
    let r_opt = r + 1e-4 * spec.equity_buyer_funding_spread_bps;
    let steps = spec.american_exercise_steps;
    let dt = maturity / steps as f64;
    let root_dt = dt.sqrt();
    // Symmetric two-point step with an exact discounted first moment.  Unlike
    // a clipped CRR probability this remains a martingale for very small
    // volatility and for either sign of the carry.
    let shock = sigma * root_dt;
    // Use distinct up/down factors.  A reciprocal pair is only a martingale
    // when carry is zero; with non-zero carry it would replace
    // E[S_{t+dt}/S_t] by cosh((r-q)dt), producing a material zero-vol bias.
    // The common log shift keeps the two-point first moment exactly at the
    // discounted forward for every sigma, including sigma -> 0.
    let forward_log = (r - q) * dt - shock.cosh().ln();
    let up = (forward_log + shock).exp();
    let down = (forward_log - shock).exp();
    let p = 0.5;
    let cb_discount = (-(r + market.hazard_rate(0.5 * maturity).max(0.0)) * dt).exp();
    let option_discount = (-r_opt * dt).exp();

    let baseline_config = TfLatticeConfig {
        steps_per_year: 32,
        max_steps: 256,
        include_convergence: false,
        ..TfLatticeConfig::default()
    };
    let baseline_current_market = {
        let mut bumped = market.clone();
        if let Some(terms) = bumped.cross_currency {
            bumped.spot = spot / terms.parity_fx_multiplier();
        } else {
            bumped.spot = spot;
        }
        if let Some(surface) = bumped.equity_surface.as_mut() {
            surface.spot = bumped.spot;
        }
        bumped
    };
    let baseline_current = price_tf_lattice(
        contract,
        &baseline_current_market,
        &baseline_config,
        &DiagnosticsRequest::default(),
    )?
    .total_price;
    let credit_floor_offset = spec.cb_market_dirty_price - baseline_current;

    let price_ascot_option_for_spot = |spot_override: f64| {
        if !spot_override.is_finite() || spot_override <= 0.0 {
            return Err(CbPricingError::InvalidRequest(
                "ASCOT spot override must be finite and positive".into(),
            ));
        }
        let mut bumped_market = market.clone();
        if let Some(terms) = bumped_market.cross_currency {
            bumped_market.spot = spot_override / terms.parity_fx_multiplier();
        } else {
            bumped_market.spot = spot_override;
        }
        if let Some(surface) = bumped_market.equity_surface.as_mut() {
            surface.spot = bumped_market.spot;
        }
        let baseline_price = price_tf_lattice(
            contract,
            &bumped_market,
            &baseline_config,
            &DiagnosticsRequest::default(),
        )?
        .total_price;
        let underlying_cb_model_price = baseline_price + credit_floor_offset;

        let mut remaining_bond_floor = vec![0.0; steps + 1];
        for (step, floor_slot) in remaining_bond_floor.iter_mut().enumerate() {
            let time = step as f64 * dt;
            let remaining_notional = contract.outstanding_principal_after_events_at(time);
            if step == steps {
                *floor_slot = remaining_notional;
                continue;
            }
            let discount_time = market.discount_factor(time);
            if !discount_time.is_finite() || discount_time <= 0.0 {
                return Err(CbPricingError::Market(CbMarketError::InvalidMarketInput(
                    "ASCOT tree discount factor must be finite and positive".into(),
                )));
            }
            *floor_slot = cashflows
                .iter()
                .filter(|(cash_time, _, _)| *cash_time > time)
                .map(|(cash_time, cash, discount)| {
                    cash * discount / discount_time
                        * (-1e-4 * spec.asset_swap_spread_bps * (cash_time - time)).exp()
                })
                .sum::<f64>();
            if !floor_slot.is_finite() {
                return Err(CbPricingError::NonFiniteResult);
            }
        }

        let mut cb_values = vec![0.0; steps + 1];
        let mut ascot_values = vec![0.0; steps + 1];
        let final_strike = contract.outstanding_principal_after_events_at(maturity);
        let node_spot = |level: usize, index: usize| {
            spot_override * up.powi(index as i32) * down.powi((level - index) as i32)
        };
        for j in 0..=steps {
            let node_spot = node_spot(steps, j);
            let parity = contract.state.conversion_ratio * node_spot;
            let cb_value = parity.max(final_strike);
            cb_values[j] = cb_value;
            ascot_values[j] = (cb_value - final_strike).max(0.0);
        }

        let call_cap = contract
            .spec
            .spec
            .issuer_calls
            .iter()
            .filter_map(|call| {
                // Call prices in the resolved specification are scaled by the
                // principal schedule in the same way as cashflow events.
                let price = call.price * face / face_per_unit;
                price.is_finite().then_some(price)
            })
            .min_by(f64::total_cmp);
        for step in (0..steps).rev() {
            let time = step as f64 * dt;
            let remaining_floor = remaining_bond_floor[step];
            let remaining_notional = contract.outstanding_principal_after_events_at(time);
            let recall_strike = remaining_notional
                + initial_swap_penalty
                    * (1.0 - time / maturity)
                        .max(0.0)
                        .powf(spec.recall_penalty_amortization_power);
            let call_window_active = contract.state.soft_call_active
                || contract.spec.spec.issuer_calls.iter().any(|call| {
                    let start = (call.start_date - contract.valuation_date).max(0) as f64 / 365.0;
                    let end = (call.end_date - contract.valuation_date).max(0) as f64 / 365.0;
                    time + 0.5 * dt >= start && time - 0.5 * dt <= end
                });
            for j in 0..=step {
                let node_spot = node_spot(step, j);
                let parity = contract.state.conversion_ratio * node_spot;
                let cb_cont = cb_discount * (p * cb_values[j + 1] + (1.0 - p) * cb_values[j]);
                let mut cb_value = cb_cont.max(parity).max(remaining_floor);
                if call_window_active && let Some(cap) = call_cap {
                    cb_value = cb_value.min(cap.max(parity));
                }
                let ascot_cont =
                    option_discount * (p * ascot_values[j + 1] + (1.0 - p) * ascot_values[j]);
                let ascot_exercise = (parity.max(cb_value) - recall_strike).max(0.0);
                cb_values[j] = cb_value;
                ascot_values[j] = ascot_cont.max(ascot_exercise);
            }
        }

        // The observed CB quote is frozen for this spot Greek. Its immediate
        // exercise floor therefore has zero spot derivative at every bump.
        let option_value = ascot_values[0].max(intrinsic_ascot_option_value);
        if !option_value.is_finite() || !underlying_cb_model_price.is_finite() {
            return Err(CbPricingError::NonFiniteResult);
        }
        Ok((option_value, underlying_cb_model_price))
    };

    let (model_ascot_american_option_value, _) = price_ascot_option_for_spot(spot)?;
    let ascot_time_value_over_intrinsic =
        (model_ascot_american_option_value - intrinsic_ascot_option_value).max(0.0);
    let bump = 0.005 * spot;
    let (option_up, cb_up) = price_ascot_option_for_spot(spot + bump)?;
    let (option_down, cb_down) = price_ascot_option_for_spot((spot - bump).max(1e-8))?;
    let denominator_delta = 2.0 * bump;
    let ascot_option_delta_per_unit = (option_up - option_down) / denominator_delta;
    let cb_delta_per_unit = (cb_up - cb_down) / denominator_delta;
    let ascot_effective_leverage_multiple = (spec.cb_market_dirty_price
        / model_ascot_american_option_value.max(1e-6))
        * (ascot_option_delta_per_unit.abs() / cb_delta_per_unit.abs().max(1e-6));

    let target_credit_strip_pv = if spec.cb_market_dirty_price <= model_ascot_american_option_value
    {
        0.01 * face
    } else {
        spec.cb_market_dirty_price - model_ascot_american_option_value
    };
    let implied_breakeven_asset_swap_spread_bps = brent_solve(
        |spread| credit_strip_pv(spread) - target_credit_strip_pv,
        -400.0,
        5_000.0,
        1e-12,
        300,
    )
    .map_err(|error| CbPricingError::Solver(format!("ASCOT spread solve failed: {error}")))?;

    let outputs = [
        credit_strip_dirty_value,
        par_asset_swap_upfront_payment,
        initial_recall_strike_price,
        intrinsic_ascot_option_value,
        model_ascot_american_option_value,
        ascot_time_value_over_intrinsic,
        implied_breakeven_asset_swap_spread_bps,
        credit_buyer_spread_dv01,
        ascot_option_delta_per_unit,
        ascot_effective_leverage_multiple,
    ];
    if outputs.iter().any(|value| !value.is_finite()) {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(AscotCashflowScheduleReport {
        credit_strip_dirty_value,
        par_asset_swap_upfront_payment,
        initial_recall_strike_price,
        intrinsic_ascot_option_value,
        model_ascot_american_option_value,
        ascot_time_value_over_intrinsic,
        implied_breakeven_asset_swap_spread_bps,
        credit_buyer_spread_dv01,
        ascot_option_delta_per_unit,
        ascot_effective_leverage_multiple,
    })
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AfvIftCbRiskReport {
    pub valuation: ConvertibleBondReport,
    pub ift_greeks: crate::afv::AfvPdeIftGreeksReport,
    pub bond_floor_rho: f64,
    pub bond_floor_cs01: f64,
    pub pde_solves: usize,
}

/// Single-pass AFV risk, with an optional extra valuation for calendar theta.
pub fn evaluate_afv_ift_cb_risk(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    afv_config: &AfvPdeConfig,
    theta_days: Option<f64>,
    diagnostics: &DiagnosticsRequest,
) -> Result<AfvIftCbRiskReport, CbPricingError> {
    crate::pide::require_immediate_conversion(contract)?;
    market.validate_for_pricing()?;
    if !contract.spec.spec.face_per_unit.is_finite() || contract.spec.spec.face_per_unit <= 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "face_per_unit must be finite and positive".into(),
        ));
    }
    if theta_days.is_some_and(|days| {
        !days.is_finite()
            || days <= 0.0
            || days > f64::from(i32::MAX)
            || (days - days.round()).abs() > 1e-12
            || contract
                .valuation_date
                .days()
                .checked_add(days as i32)
                .is_none()
    }) {
        return Err(CbPricingError::InvalidRequest(
            "theta_days must be a positive whole number within the date range".into(),
        ));
    }
    let (ift_greeks, _, mut pde_solves) = crate::afv::price_afv_pde_with_ift_greeks_and_bond_vega(
        contract,
        market,
        afv_config,
        diagnostics,
    )?;
    let result = &ift_greeks.pde_result;
    let mut theta = 0.0;
    if let Some(days) = theta_days {
        let count = std::cell::Cell::new(0);
        let rolled = rolled_price_with(contract, market, days as i32, &|c, m| {
            let (result, solves) = crate::afv::price_afv_pde_with_solve_count(
                c,
                m,
                afv_config,
                &DiagnosticsRequest {
                    include_convergence: false,
                    ..Default::default()
                },
            )?;
            count.set(count.get() + solves);
            Ok(result.total_price)
        })?;
        pde_solves += count.get();
        theta = (rolled - result.total_price) / days;
    }
    let parity = contract.state.conversion_ratio * market.effective_spot()
        / contract.spec.spec.face_per_unit
        * 100.0;
    let capability = match result.diagnostics.capability.status {
        crate::diagnostics::CapabilityStatus::Supported => ModelCapability::Exact,
        crate::diagnostics::CapabilityStatus::Approximation => ModelCapability::Approximate,
        _ => ModelCapability::Unsupported,
    };
    let valuation = ConvertibleBondReport {
        fair_value: None,
        model_price: result.total_price,
        parity,
        premium: cash_to_per_100(contract, result.total_price) - parity,
        bond_floor: result.bond_floor,
        equity_value: result.equity_value,
        greeks: Greeks {
            delta: ift_greeks.delta,
            gamma: ift_greeks.gamma,
            vega: ift_greeks.vega,
            rho: ift_greeks.rho,
            // Match the existing Greeks convention: derivative per unit hazard.
            cs01: ift_greeks.omicron_credit,
            theta,
            key_rate_dv01: Vec::new(),
        },
        diagnostics: result.diagnostics.clone(),
        parity_report: None,
        capability,
    };
    Ok(AfvIftCbRiskReport {
        valuation,
        bond_floor_rho: ift_greeks.bond_floor_rho,
        bond_floor_cs01: 1e-4 * ift_greeks.bond_floor_omicron,
        ift_greeks,
        pde_solves,
    })
}

fn surrogate_market_matches(
    base: &ConvertibleMarketSnapshot,
    market: &ConvertibleMarketSnapshot,
) -> bool {
    let vol = |m: &ConvertibleMarketSnapshot| m.equity_surface.map_or(0.0, |v| v.flat_volatility);
    let perturbation = CbScenarioPerturbation {
        spot_multiplier: market.spot / base.spot,
        vol_shift: vol(market) - vol(base),
        rate_shift: -market.discount_factor(1.0).ln() + base.discount_factor(1.0).ln(),
        credit_spread_shift: market.hazard_rate(1.0) - base.hazard_rate(1.0),
    };
    let Ok(mut expected) = scenario_market(base, &perturbation) else {
        return false;
    };
    let close = |a: f64, b: f64| (a - b).abs() <= 2e-12 * (1.0 + a.abs().max(b.abs()));
    if expected.discount_curve.times != market.discount_curve.times
        || expected.discount_curve.discounts.len() != market.discount_curve.discounts.len()
        || !expected
            .discount_curve
            .discounts
            .iter()
            .zip(&market.discount_curve.discounts)
            .all(|(&a, &b)| close(a, b))
    {
        return false;
    }
    expected.discount_curve = market.discount_curve.clone();
    match (&expected.credit_curve, &market.credit_curve) {
        (Some(a), Some(b))
            if a.pillar_times == b.pillar_times
                && a.hazard_rates.len() == b.hazard_rates.len()
                && a.hazard_rates
                    .iter()
                    .zip(&b.hazard_rates)
                    .all(|(&a, &b)| close(a, b)) => {}
        (None, None) => {}
        (Some(a), None) if a.hazard_rates.iter().all(|h| *h == 0.0) => {}
        _ => return false,
    }
    expected.credit_curve = market.credit_curve.clone();
    expected.spot = market.spot;
    if let (Some(a), Some(b)) = (&mut expected.equity_surface, market.equity_surface) {
        if !close(a.flat_volatility, b.flat_volatility) {
            return false;
        }
        a.flat_volatility = b.flat_volatility;
        a.spot = b.spot;
    }
    expected == *market
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConversionDeliveryRiskReport {
    pub value: f64,
    pub parameter_tangents: Vec<f64>,
    /// Ex-claim price change per calendar day; paid delivery/default cash is excluded.
    pub theta_per_day: Option<f64>,
}

/// Roll an explicitly elected receivable, not an expired unconverted bond.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_conversion_delivery_risk(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    pending: &crate::pide::ResolvedConversionDelivery,
    jumps: Option<crate::pide::CcbJumpModel>,
    config: &crate::pide::JumpAfvPideConfig,
    policy: &crate::pide::ConversionDeliveryPolicy,
    parameters: &[crate::pide::JumpRiskParameter],
    theta_days: Option<u32>,
) -> Result<ConversionDeliveryRiskReport, CbPricingError> {
    if theta_days.is_some_and(|d| {
        d == 0
            || d > i32::MAX as u32
            || market.valuation_date.days().checked_add(d as i32).is_none()
    }) {
        return Err(CbPricingError::InvalidRequest(
            "invalid pending-delivery theta days".into(),
        ));
    }
    let (value, parameter_tangents) = crate::pide::price_resolved_conversion_delivery(
        contract, market, pending, jumps, config, policy, parameters,
    )?;
    let theta_per_day = theta_days
        .map(|days| {
            let rolled = shift_market(market, days as i32, days as f64 / 365.0)?;
            let next = crate::pide::price_resolved_conversion_delivery(
                contract,
                &rolled,
                pending,
                jumps,
                config,
                policy,
                &[],
            )?
            .0;
            Ok::<_, CbPricingError>((next - value) / days as f64)
        })
        .transpose()?;
    Ok(ConversionDeliveryRiskReport {
        value,
        parameter_tangents,
        theta_per_day,
    })
}
