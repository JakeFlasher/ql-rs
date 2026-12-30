use super::engine_dispatch::{bump_credit, set_spot, try_price_cb, validate_price_inputs};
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
use ql_ad::{Dual2, Real, ScaledJetCoeff};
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
        validate_theta_days(self.theta_days)
    }
}

pub(super) fn validate_theta_days(days: f64) -> Result<(), CbPricingError> {
    if !(1.0..=f64::from(i32::MAX)).contains(&days) || days.fract() != 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "theta_days must be a positive whole number within the date range".into(),
        ));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DiagnosticsRequestWithRisk {
    pub diagnostics: DiagnosticsRequest,
    pub risk: RiskRequest,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Greeks {
    /// Cash change per unit change in the quoted stock price.
    pub delta: f64,
    pub gamma: f64,
    pub vega: f64,
    /// Ex-claim cash change per calendar day.
    pub theta: f64,
    pub rho: f64,
    /// Derivative per unit hazard, not per basis point.
    pub cs01: f64,
    /// Signed cash changes per one-basis-point zero-rate shift at each pillar.
    pub key_rate_dv01: Vec<f64>,
}

impl Greeks {
    /// Price change for a one-basis-point parallel hazard shift.
    pub fn cs01_per_bp(&self) -> f64 {
        self.cs01 * 1e-4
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
    /// Signed cash changes per one-basis-point hazard shift at each pillar.
    pub key_rate_cs01: Vec<f64>,
    pub sum_key_rate_cs01: f64,
    /// Signed cash change per one-basis-point parallel hazard shift.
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
    /// Closing prices in the share units in force on this date.
    pub market: ConvertibleMarketSnapshot,
    /// Realized coupon cash per bond unit since the previous close, including
    /// any coupon recovered at default. This replaces projected coupons.
    pub coupon_cash_per_unit: f64,
    /// Realized dividend cash per opening share over the same interval.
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
    /// Signed shares held per bond unit at the opening close.
    pub hedge_shares_per_unit: f64,
    pub cb_price_pnl: f64,
    pub short_equity_pnl: f64,
    /// Total supplied coupons plus contractual principal and recovery received.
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

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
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

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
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

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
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
pub(crate) fn cash_to_per_100(contract: &ResolvedConvertibleBond, cash: f64) -> f64 {
    let face = contract.spec.spec.face_per_unit;
    let scaled = cash * 100.;
    if scaled.is_finite() {
        scaled / face
    } else {
        (ScaledJetCoeff::from_f64(cash) * 100. / face).to_f64()
    }
}

#[inline]
pub(super) fn per_100_to_cash(contract: &ResolvedConvertibleBond, price: f64) -> f64 {
    let face = contract.spec.spec.face_per_unit;
    let scaled = price * face;
    if scaled.is_finite() {
        scaled / 100.
    } else {
        (ScaledJetCoeff::from_f64(price) * face / 100.).to_f64()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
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

const SURROGATE_VERSION: &str = "cb-chebyshev/v1";

fn surrogate_coordinates(market: &ConvertibleMarketSnapshot) -> [f64; 4] {
    [
        market.spot,
        market
            .equity_surface
            .as_ref()
            .map_or(0.0, |s| s.flat_volatility),
        -market.discount_factor(1.0).max(1e-300).ln(),
        market.hazard_rate(1.0).max(0.0),
    ]
}

impl CbFeatureRecord {
    fn coordinates(&self) -> [f64; 4] {
        [
            self.spot,
            self.flat_volatility,
            self.zero_rate_1y,
            self.hazard_rate_1y,
        ]
    }
}

fn training_bounds(records: &[CbFeatureRecord]) -> Result<[(f64, f64); 4], CbPricingError> {
    let mut bounds = [(f64::INFINITY, f64::NEG_INFINITY); 4];
    for record in records {
        for ((lo, hi), value) in bounds.iter_mut().zip(record.coordinates()) {
            if !value.is_finite() {
                return Err(CbPricingError::InvalidRequest(
                    "surrogate features must be finite".into(),
                ));
            }
            *lo = lo.min(value);
            *hi = hi.max(value);
        }
    }
    Ok(bounds)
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
    let [spot, flat_volatility, zero_rate_1y, hazard_rate_1y] = surrogate_coordinates(market);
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
    let [spot_bounds, vol_bounds, rate_bounds, credit_bounds] = training_bounds(&records)?;
    Ok(CbSurrogateDataset {
        event_state_version: contract.state.event_version.0.clone(),
        event_state_key: records[0].event_state_key.clone(),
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
    let bounds = [
        dataset.spot_bounds,
        dataset.vol_bounds,
        dataset.rate_bounds,
        dataset.credit_bounds,
    ];
    if !valid_box(bounds) || bounds != training_bounds(&dataset.records)? {
        return Err(CbPricingError::InvalidRequest(
            "surrogate training bounds are outside their domain".into(),
        ));
    }
    let frozen = dataset.records[0].frozen_inputs.as_ref().ok_or_else(|| {
        CbPricingError::InvalidRequest("surrogate training requires frozen typed inputs".into())
    })?;
    for record in dataset.records.iter().chain(held_out_records) {
        if dataset.event_state_key.is_none()
            || record.event_state_version != dataset.event_state_version
            || record.event_state_key != dataset.event_state_key
        {
            return Err(CbPricingError::InvalidRequest(
                "surrogate records have inconsistent event-state keys or versions".into(),
            ));
        }
        let targets = [
            record.trusted_model_price,
            record.trusted_bond_floor,
            record.trusted_equity_value,
        ];
        if targets.iter().any(|x| !x.is_finite())
            || record.frozen_inputs.as_ref().is_none_or(|inputs| {
                inputs.spec != frozen.spec
                    || inputs.market.validate_for_pricing().is_err()
                    || record.coordinates() != surrogate_coordinates(&inputs.market)
                    || !surrogate_market_matches(&frozen.market, &inputs.market)
            })
        {
            return Err(CbPricingError::InvalidRequest(
                "surrogate sample is non-finite or inconsistent with its frozen inputs".into(),
            ));
        }
    }
    let multi_indices = chebyshev_multi_indices(max_degree);
    let row = |r: &CbFeatureRecord| chebyshev_basis_row(r.coordinates(), bounds, &multi_indices);
    let rows = dataset.records.iter().map(row).collect::<Vec<_>>();
    let (price_coefficients, bond_floor_coefficients) =
        solve_ridge_coefficients(&rows, &dataset.records, ridge_lambda)?;
    let mut error_norm = 0.0_f64;
    for (basis, record) in rows.iter().zip(&dataset.records) {
        let residual = dot_coefficients(basis, &price_coefficients) - record.trusted_model_price;
        error_norm = error_norm.hypot(residual);
    }
    let in_sample_rmse = error_norm / (dataset.records.len() as f64).sqrt();
    if !in_sample_rmse.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    let mut held_out_max_abs_error = 0_f64;
    for record in held_out_records {
        let error = (dot_coefficients(&row(record), &price_coefficients)
            - record.trusted_model_price)
            .abs();
        if !error.is_finite() {
            return Err(CbPricingError::NonFiniteResult);
        }
        held_out_max_abs_error = held_out_max_abs_error.max(error);
    }
    let certified_error_envelope = in_sample_rmse.max(held_out_max_abs_error);
    Ok(CbChebyshevSurrogate {
        frozen_inputs: Some(frozen.clone()),
        model_version: SURROGATE_VERSION.into(),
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
    validate_price_inputs(contract, market, request)?;
    let bounds = [
        surrogate.spot_bounds,
        surrogate.vol_bounds,
        surrogate.rate_bounds,
        surrogate.credit_bounds,
    ];
    if !valid_box(bounds)
        || !(1..=3).contains(&surrogate.max_degree)
        || surrogate.multi_indices.len() != basis_size(surrogate.max_degree)
        || surrogate.multi_indices.len() != surrogate.price_coefficients.len()
        || surrogate.multi_indices.len() != surrogate.bond_floor_coefficients.len()
        || surrogate
            .multi_indices
            .iter()
            .enumerate()
            .any(|(i, index)| {
                index.iter().any(|degree| *degree > surrogate.max_degree)
                    || index.iter().sum::<usize>() > surrogate.max_degree
                    || surrogate.multi_indices[..i].contains(index)
            })
    {
        return Err(CbPricingError::InvalidRequest(
            "surrogate basis metadata is inconsistent".into(),
        ));
    }
    let values = surrogate_coordinates(market);
    let inside_box = values
        .iter()
        .zip(bounds)
        .all(|(value, (lower, upper))| (lower..=upper).contains(value));
    let frozen_matches = surrogate.frozen_inputs.as_ref().is_some_and(|inputs| {
        inputs.spec == contract.spec.spec
            && inputs.market.validate_for_pricing().is_ok()
            && surrogate_market_matches(&inputs.market, market)
    });
    let state_matches = frozen_matches
        && surrogate
            .event_state_key
            .as_ref()
            .is_some_and(|key| *key == contract.event_state_key(&contract.calendar))
        && contract.state.event_version.0 == surrogate.event_state_version;
    let envelope = surrogate.certified_error_envelope;
    let envelope_ok = surrogate.model_version == SURROGATE_VERSION
        && surrogate.max_allowed_envelope.is_finite()
        && envelope.is_finite()
        && envelope <= surrogate.max_allowed_envelope
        && [surrogate.in_sample_rmse, surrogate.held_out_max_abs_error]
            .into_iter()
            .all(|error| (0.0..=envelope).contains(&error));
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
                if !(lower..=upper).contains(&value) {
                    reasons.push(format!(
                        "{name} query {value:.8} is outside [{lower:.8}, {upper:.8}]"
                    ));
                }
            }
        }
        if !envelope_ok {
            reasons.push(
                "surrogate version or empirical error envelope is invalid or outside its bound"
                    .to_string(),
            );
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

    let variables = std::array::from_fn(|i| Dual2::<4>::variable(values[i], i));
    let row = chebyshev_basis_row(variables, bounds, &surrogate.multi_indices);
    let price = dot_coefficients(&row, &surrogate.price_coefficients);
    let bond_floor = dot_coefficients(&row, &surrogate.bond_floor_coefficients);
    let equity_value = (price.val - bond_floor.val).max(0.0);
    if !price.val.is_finite()
        || !bond_floor.val.is_finite()
        || !equity_value.is_finite()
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
        equity_value,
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
    set_spot(&mut market, base_market.spot * perturbation.spot_multiplier);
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

// Number of terms of total degree at most d in four variables.
fn basis_size(d: usize) -> usize {
    (d + 1..=d + 4).product::<usize>() / 24
}

fn chebyshev_multi_indices(max_degree: usize) -> Vec<[usize; 4]> {
    let mut indices = Vec::with_capacity(basis_size(max_degree));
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

fn valid_box(bounds: [(f64, f64); 4]) -> bool {
    bounds
        .into_iter()
        .all(|(lo, hi)| lo <= hi && (hi - lo).is_finite())
}

// Form T0 through T3 once per coordinate. Subtract the endpoint before
// scaling so fitting and AD agree even if the midpoint is unrepresentable.
fn chebyshev_basis_row<T: Real>(
    values: [T; 4],
    bounds: [(f64, f64); 4],
    indices: &[[usize; 4]],
) -> Vec<T> {
    let basis: [_; 4] = std::array::from_fn(|i| {
        let (lo, hi) = bounds[i];
        let x = if hi == lo {
            T::zero()
        } else {
            (values[i] - lo) / (hi - lo) * 2. - 1.
        };
        let twice = x * 2.;
        let t2 = twice * x - 1.;
        [T::one(), x, t2, twice * t2 - x]
    });
    indices
        .iter()
        .map(|&[a, b, c, d]| basis[0][a] * basis[1][b] * basis[2][c] * basis[3][d])
        .collect()
}

fn dot_coefficients<T: Real>(row: &[T], coefficients: &[f64]) -> T {
    row.iter()
        .zip(coefficients)
        .fold(T::zero(), |sum, (&x, &c)| sum + x * c)
}

// The price and cash floor share the same design and ridge penalty. Append
// both right-hand sides to one normal matrix and eliminate them together.
fn solve_ridge_coefficients(
    rows: &[Vec<f64>],
    records: &[CbFeatureRecord],
    ridge_lambda: f64,
) -> Result<(Vec<f64>, Vec<f64>), CbPricingError> {
    let n = rows[0].len();
    let mut matrix = vec![vec![0.; n + 2]; n];
    for (row, r) in rows.iter().zip(records) {
        for (&x, eq) in row.iter().zip(&mut matrix) {
            for (entry, &y) in eq.iter_mut().zip(row) {
                *entry += x * y;
            }
            eq[n] += x * r.trusted_model_price;
            eq[n + 1] += x * r.trusted_bond_floor;
        }
    }
    for (i, row) in matrix.iter_mut().enumerate() {
        row[i] += ridge_lambda;
    }
    for column in 0..n {
        let pivot = (column..n)
            .max_by(|&a, &b| matrix[a][column].abs().total_cmp(&matrix[b][column].abs()))
            .unwrap();
        let diagonal = matrix[pivot][column];
        if diagonal.abs() <= 1e-14 || !diagonal.is_finite() {
            return Err(CbPricingError::Solver(
                "Chebyshev normal equations are singular".into(),
            ));
        }
        matrix.swap(column, pivot);
        for value in &mut matrix[column][column..] {
            *value /= diagonal;
        }
        for i in 0..n {
            let factor = matrix[i][column];
            if i != column && factor != 0. {
                for j in column..n + 2 {
                    matrix[i][j] -= factor * matrix[column][j];
                }
            }
        }
    }
    if matrix
        .iter()
        .any(|row| !row[n].is_finite() || !row[n + 1].is_finite())
    {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(matrix.iter().map(|r| (r[n], r[n + 1])).unzip())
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
            .all(|(&a, &b)| close(a.ln(), b.ln()))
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
