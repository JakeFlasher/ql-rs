use super::engine_dispatch::{bump_credit, try_price_cb};
use crate::afv::{
    AfvPdeConfig, CoupledClausePdeConfig, CtmcConfig, HestonCbConfig, TwoFactorCbConfig,
};
use crate::analytics::{ParityReport, ThreeLineZone, accrued_interest_per_100};
use crate::diagnostics::{DiagnosticsRequest, ModelDiagnostics};
use crate::errors::CbPricingError;
use crate::hybrid_amc::HwHazardCbModel;
use crate::lattice::{TfLatticeConfig, WillowTreeConfig};
use crate::lsmc::LsmcConfig;
use crate::market::ConvertibleMarketSnapshot;
use crate::resolve::ResolvedConvertibleBond;
use crate::state::EventStateKey;
use ql_ad::{Dual2, Real};
use ql_models::{CalibratedSlvModel, HestonParams, SlvLeverageSlice};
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

    pub(super) fn calibrated(&self) -> Result<CalibratedSlvModel<f64>, CbPricingError> {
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
pub(super) fn cash_to_per_100(contract: &ResolvedConvertibleBond, cash: f64) -> f64 {
    cash * 100.0 / contract.spec.spec.face_per_unit
}

#[inline]
pub(super) fn per_100_to_cash(contract: &ResolvedConvertibleBond, price: f64) -> f64 {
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
