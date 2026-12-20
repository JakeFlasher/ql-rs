//! Multi-venue regime-switching, Parisian delisting-cascade, and post-July-2024
//! securities-lending nonlinear HJB-PIDE engine for Chinese convertible bonds.
//!
//! Implements coupled discrete-continuous backward valuation across exchange
//! price-limit regimes (`北交所 ±30%`, `科创/创业板 ±20%`, `主板 ±10%`, `ST/*ST ±5%`,
//! and `老三板` NEEQ delisting recovery), credit-rating institutional suitability
//! cliffs (`AA-`), `20`-trading-day Parisian face-value/market-cap delisting clocks,
//! targeted convertible (`定向可转债`) lock-up/SOE-floored ratchets and SZSE
//! Guideline No. 15 (2025 rev.) Arts. 14–16, 20, 27, 41 clauses, exact `i128`
//! Fen conversion and odd-lot cash settlement, and post-July-2024 short-margin
//! (`100%` / `120%` / unhedged) nonlinear HJB-PIDE pricing with linearized
//! active-policy tangent sensitivities.

use crate::errors::CbPricingError;
use crate::pide::CcbJumpModel;
use ql_ad::{Dual, Real};
use serde::{Deserialize, Serialize};

fn invalid_req(msg: impl Into<String>) -> CbPricingError {
    CbPricingError::InvalidRequest(msg.into())
}

fn solver_err(msg: impl Into<String>) -> CbPricingError {
    CbPricingError::Solver(msg.into())
}

/// Chinese equity listing venue and daily price-limit regime.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ChinaVenueRegime {
    /// SSE / SZSE Main Board (`主板`), statutory daily price-limit band `±10%`.
    MainBoard,
    /// SZSE ChiNext / SSE STAR Market (`创业板 / 科创板`), statutory band `±20%`.
    ChiNextStar,
    /// Beijing Stock Exchange (`北交所`), statutory daily price-limit band `±30%`.
    Bse,
    /// Risk-Warning Board (`ST / *ST`), statutory daily price-limit band `±5%`.
    RiskWarningSt,
    /// Delisted to NEEQ / Two-Net-and-Delisted Board (`老三板`), absorbing recovery state.
    DelistedNeeq,
}

impl ChinaVenueRegime {
    /// All five venue states in canonical index order.
    pub const ALL: [Self; 5] = [
        Self::MainBoard,
        Self::ChiNextStar,
        Self::Bse,
        Self::RiskWarningSt,
        Self::DelistedNeeq,
    ];

    /// Active exchange-listed venue states (excluding `DelistedNeeq`).
    pub const ALL_LISTED: [Self; 4] = [
        Self::MainBoard,
        Self::ChiNextStar,
        Self::Bse,
        Self::RiskWarningSt,
    ];

    /// Canonical dense array index in `0..5`.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::MainBoard => 0,
            Self::ChiNextStar => 1,
            Self::Bse => 2,
            Self::RiskWarningSt => 3,
            Self::DelistedNeeq => 4,
        }
    }

    /// Statutory symmetric daily price-limit fraction `b_m`, or `None` when delisted.
    #[must_use]
    pub const fn daily_price_limit_pct(self) -> Option<f64> {
        match self {
            Self::MainBoard => Some(0.10),
            Self::ChiNextStar => Some(0.20),
            Self::Bse => Some(0.30),
            Self::RiskWarningSt => Some(0.05),
            Self::DelistedNeeq => None,
        }
    }

    /// Log-return support `[ln(1 - b_m), ln(1 + b_m)]` for active listed venues.
    #[must_use]
    pub fn log_return_band(self) -> Option<(f64, f64)> {
        self.daily_price_limit_pct()
            .map(|b| ((1.0 - b).ln(), (1.0 + b).ln()))
    }

    /// Whether the security has been absorbed into NEEQ delisting recovery.
    #[must_use]
    pub const fn is_delisted(self) -> bool {
        matches!(self, Self::DelistedNeeq)
    }
}

/// Domestic onshore credit rating tier and institutional suitability bucket.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CreditSuitabilityTier {
    /// `AAA` benchmark institutional tier.
    Aaa,
    /// `AA+` high-grade institutional tier.
    AaPlus,
    /// `AA` standard institutional core-pool cutoff.
    Aa,
    /// `AA-` institutional suitability cliff where public-fund / insurance mandates restrict entry.
    AaMinus,
    /// `A+` and below (`SubInstitutional`), triggering forced-selling liquidity spread cliffs.
    SubInstitutional,
}

impl CreditSuitabilityTier {
    /// All five credit suitability tiers in descending credit quality order.
    pub const ALL: [Self; 5] = [
        Self::Aaa,
        Self::AaPlus,
        Self::Aa,
        Self::AaMinus,
        Self::SubInstitutional,
    ];

    /// Canonical dense array index in `0..5`.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Aaa => 0,
            Self::AaPlus => 1,
            Self::Aa => 2,
            Self::AaMinus => 3,
            Self::SubInstitutional => 4,
        }
    }

    /// Whether the tier satisfies standard `AA` and above institutional core-pool eligibility.
    #[must_use]
    pub const fn is_aa_or_above(self) -> bool {
        matches!(self, Self::Aaa | Self::AaPlus | Self::Aa)
    }

    /// Default institutional suitability liquidity spread `Delta_lambda_suit(g)` (annual decimal).
    #[must_use]
    pub const fn default_suitability_spread(self) -> f64 {
        match self {
            Self::Aaa => 0.0,
            Self::AaPlus => 0.0010,
            Self::Aa => 0.0025,
            Self::AaMinus => 0.0120,
            Self::SubInstitutional => 0.0300,
        }
    }

    /// Default base annual credit hazard rate `lambda_{d,0}(g)` (Lianhe empirical calibration scale).
    #[must_use]
    pub const fn default_hazard_rate(self) -> f64 {
        match self {
            Self::Aaa => 0.0015,
            Self::AaPlus => 0.0035,
            Self::Aa => 0.0075,
            Self::AaMinus => 0.0200,
            Self::SubInstitutional => 0.0600,
        }
    }
}

/// Optional rating-downgrade put clause (`评级下调回售条款`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RatingDowngradePutSpec {
    /// Rating tier at or below which (`tier >= trigger_tier`) the downgrade put activates.
    pub trigger_tier: CreditSuitabilityTier,
    /// Cash put redemption price per bond unit (e.g. `100.5`).
    pub put_price: f64,
    /// Earliest time (in years from valuation) at which the downgrade put is exercisable.
    pub start_time: f64,
    /// Latest time (in years from valuation) at which the downgrade put is exercisable.
    pub end_time: f64,
}

/// Credit hazard, institutional `AA-` suitability cliff, and rating-migration specification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CreditSuitabilitySpec {
    /// Base annual default hazard rate `lambda_{d,0}(g)` per [`CreditSuitabilityTier`].
    pub tier_hazard_rates: [f64; 5],
    /// Institutional suitability liquidity spread `Delta_lambda_suit(g)` per tier.
    pub tier_suitability_spreads: [f64; 5],
    /// Equity-linked hazard elasticity `beta_d >= 0` in `lambda_d(S, g) = lambda_{d,0}(g) * (S_ref / S)^{beta_d}`.
    pub spot_hazard_elasticity: f64,
    /// Maximum multiplier cap on `(S_ref / S)^{beta_d}` near zero stock price.
    pub max_hazard_multiplier: f64,
    /// Bond recovery fraction of par `R_bond in [0, 1]` upon credit default.
    pub bond_recovery_rate: f64,
    /// Fractional jump loss in equity price upon issuer credit default `eta_eq in [0, 1]`.
    pub equity_default_loss: f64,
    /// Continuous-time 5x5 Markov generator `Q_rating` across [`CreditSuitabilityTier`].
    pub rating_generator: [[f64; 5]; 5],
    /// Optional rating-downgrade holder put trigger.
    pub downgrade_put: Option<RatingDowngradePutSpec>,
}

impl Default for CreditSuitabilitySpec {
    fn default() -> Self {
        Self {
            tier_hazard_rates: CreditSuitabilityTier::ALL.map(|t| t.default_hazard_rate()),
            tier_suitability_spreads: CreditSuitabilityTier::ALL
                .map(|t| t.default_suitability_spread()),
            spot_hazard_elasticity: 0.5,
            max_hazard_multiplier: 12.0,
            bond_recovery_rate: 0.35,
            equity_default_loss: 1.0,
            rating_generator: [[0.0; 5]; 5],
            downgrade_put: None,
        }
    }
}

impl CreditSuitabilitySpec {
    /// Validate credit hazard, suitability cliff, recovery, and generator invariants.
    pub fn validate(&self, maturity: f64) -> Result<(), CbPricingError> {
        if self
            .tier_hazard_rates
            .iter()
            .any(|h| !h.is_finite() || *h < 0.0)
        {
            return Err(invalid_req(
                "tier_hazard_rates must be finite and non-negative",
            ));
        }
        if self
            .tier_suitability_spreads
            .iter()
            .any(|s| !s.is_finite() || *s < 0.0)
        {
            return Err(invalid_req(
                "tier_suitability_spreads must be finite and non-negative",
            ));
        }
        if !self.spot_hazard_elasticity.is_finite()
            || self.spot_hazard_elasticity < 0.0
            || !self.max_hazard_multiplier.is_finite()
            || self.max_hazard_multiplier < 1.0
        {
            return Err(invalid_req(
                "spot_hazard_elasticity must be >= 0 and max_hazard_multiplier >= 1",
            ));
        }
        if !self.bond_recovery_rate.is_finite()
            || !(0.0..=1.0).contains(&self.bond_recovery_rate)
            || !self.equity_default_loss.is_finite()
            || !(0.0..=1.0).contains(&self.equity_default_loss)
        {
            return Err(invalid_req(
                "bond_recovery_rate and equity_default_loss must lie in [0, 1]",
            ));
        }
        for (r, row) in self.rating_generator.iter().enumerate() {
            if row.iter().any(|x| !x.is_finite()) {
                return Err(invalid_req("rating_generator entries must be finite"));
            }
            let mut off_sum = 0.0;
            for (c, &q) in row.iter().enumerate() {
                if c != r {
                    if q < 0.0 {
                        return Err(invalid_req(
                            "rating_generator off-diagonal rates must be non-negative",
                        ));
                    }
                    off_sum += q;
                }
            }
            if (row[r] + off_sum).abs() > 1e-10 {
                return Err(invalid_req(
                    "rating_generator rows must sum to zero (Q_gg = -sum_{k!=g} Q_gk)",
                ));
            }
        }
        if let Some(put) = self.downgrade_put
            && (!put.put_price.is_finite()
                || put.put_price <= 0.0
                || !put.start_time.is_finite()
                || !put.end_time.is_finite()
                || put.start_time < 0.0
                || put.start_time > put.end_time
                || put.end_time > maturity + 1e-12)
        {
            return Err(invalid_req(
                "invalid RatingDowngradePutSpec price or window",
            ));
        }
        Ok(())
    }

    pub(crate) fn has_off_diagonal_transitions(&self) -> bool {
        for (r, row) in self.rating_generator.iter().enumerate() {
            for (c, &q) in row.iter().enumerate() {
                if r != c && q > 0.0 {
                    return true;
                }
            }
        }
        false
    }
}

/// Post-July-2024 CSRC securities-lending (`融券`) short-margin regime.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum ShortMarginTier {
    /// Public mutual funds, social security, and insurance mandates (`100%` minimum margin).
    PublicFund100Pct,
    /// Private securities investment funds and quantitative strategies (`120%` minimum margin).
    PrivateStrategy120Pct,
    /// Explicit margin ratio `mu_short`; rejected if `< 1.0` when post-July-2024 rules are enforced.
    CustomRatio(f64),
    /// Suspended `转融券` / zero-locate long-only regime where delta shorting is prohibited.
    UnhedgedLongOnly,
}

impl ShortMarginTier {
    /// Effective short-margin ratio `Some(mu_short)` when shorting is permitted, or `None` when long-only.
    pub fn margin_ratio(
        self,
        enforce_post_july_2024_margin: bool,
    ) -> Result<Option<f64>, CbPricingError> {
        match self {
            Self::PublicFund100Pct => Ok(Some(1.00)),
            Self::PrivateStrategy120Pct => Ok(Some(1.20)),
            Self::CustomRatio(mu) => {
                if !mu.is_finite() || mu < 0.0 {
                    return Err(invalid_req(
                        "short margin ratio must be finite and non-negative",
                    ));
                }
                if enforce_post_july_2024_margin && mu < 1.0 {
                    return Err(invalid_req(
                        "post-July-2024 CSRC rules require short margin ratio >= 1.00 (100%)",
                    ));
                }
                Ok(Some(mu))
            }
            Self::UnhedgedLongOnly => Ok(None),
        }
    }
}

/// Nonlinear HJB discrete solver mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NonlinearHjbSolverMode {
    /// Rannacher-started Crank-Nicolson with primal-dual Howard policy iteration.
    #[default]
    HowardPolicyIteration,
    /// Full-grid proximal Picard fixed-point iteration solving the identical discrete LCP.
    PicardFixedPoint,
}

/// Post-July-2024 securities-lending (`转融通 / 融券`) and `T+1` settlement friction specification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SecuritiesLendingFrictionSpec {
    /// Base annual stock-borrow fee `q_borrow >= 0` (added to any term-structure curve knots).
    pub base_borrow_fee: f64,
    /// Optional piecewise-linear term-structure knots `(time_years, fee_rate)` for `q_borrow(t)`.
    pub borrow_fee_knots: Vec<(f64, f64)>,
    /// Per-venue borrow fee multipliers across [`ChinaVenueRegime`] (`[1.0; 5]` by default).
    pub venue_borrow_multipliers: [f64; 5],
    /// CSRC short-sale collateral margin tier.
    pub margin_tier: ShortMarginTier,
    /// Enforce CSRC July 22, 2024 statutory `mu_short >= 1.0` floor on custom ratios.
    pub enforce_post_july_2024_margin: bool,
    /// Net margin collateral funding spread `r_fund - r_rebate >= 0`.
    pub funding_rebate_spread: f64,
    /// Annual stock-loan recall / forced squeeze hazard `lambda_recall >= 0`.
    pub recall_hazard: f64,
    /// Forced buy-in execution slippage `kappa_buyin(m) >= 0` per [`ChinaVenueRegime`].
    pub venue_buyin_slippage: [f64; 5],
    /// `T+1` unhedgeable gamma variance gap risk-aversion coefficient `gamma_gap >= 0`.
    pub gap_risk_aversion: f64,
    /// Settlement / overnight lock-up horizon `Delta_t_settle` in years (default `1.0 / 252.0`).
    pub settlement_lag_years: f64,
    /// Directional unhedged equity risk premium `Lambda_unhedged >= 0` borne under `UnhedgedLongOnly`.
    pub unhedged_equity_risk_premium: f64,
}

impl Default for SecuritiesLendingFrictionSpec {
    fn default() -> Self {
        Self {
            base_borrow_fee: 0.025,
            borrow_fee_knots: Vec::new(),
            venue_borrow_multipliers: [1.0; 5],
            margin_tier: ShortMarginTier::PublicFund100Pct,
            enforce_post_july_2024_margin: true,
            funding_rebate_spread: 0.015,
            recall_hazard: 0.20,
            venue_buyin_slippage: [0.02, 0.03, 0.04, 0.05, 0.0],
            gap_risk_aversion: 4.0,
            settlement_lag_years: 1.0 / 252.0,
            unhedged_equity_risk_premium: 0.16,
        }
    }
}

impl SecuritiesLendingFrictionSpec {
    /// Frictionless limit (`q_borrow = 0`, `r_fund - r_rebate = 0`, `lambda_recall = 0`, `gamma_gap = 0`).
    #[must_use]
    pub fn zero_friction() -> Self {
        Self {
            base_borrow_fee: 0.0,
            borrow_fee_knots: Vec::new(),
            venue_borrow_multipliers: [1.0; 5],
            margin_tier: ShortMarginTier::PublicFund100Pct,
            enforce_post_july_2024_margin: true,
            funding_rebate_spread: 0.0,
            recall_hazard: 0.0,
            venue_buyin_slippage: [0.0; 5],
            gap_risk_aversion: 0.0,
            settlement_lag_years: 1.0 / 252.0,
            unhedged_equity_risk_premium: 0.0,
        }
    }

    /// Validate post-July-2024 margin rules, borrow curve knots, and parabolicity of the `T+1` gap term.
    pub fn validate(&self) -> Result<(), CbPricingError> {
        let _ = self
            .margin_tier
            .margin_ratio(self.enforce_post_july_2024_margin)?;
        if !self.base_borrow_fee.is_finite() || self.base_borrow_fee < 0.0 {
            return Err(invalid_req(
                "base_borrow_fee must be finite and non-negative",
            ));
        }
        if self
            .borrow_fee_knots
            .iter()
            .any(|(t, q)| !t.is_finite() || *t < 0.0 || !q.is_finite() || *q < 0.0)
            || self.borrow_fee_knots.windows(2).any(|w| w[1].0 <= w[0].0)
        {
            return Err(invalid_req(
                "borrow_fee_knots must have strictly increasing non-negative times and non-negative rates",
            ));
        }
        if self
            .venue_borrow_multipliers
            .iter()
            .any(|m| !m.is_finite() || *m < 0.0)
        {
            return Err(invalid_req(
                "venue_borrow_multipliers must be finite and non-negative",
            ));
        }
        if !self.funding_rebate_spread.is_finite() || self.funding_rebate_spread < 0.0 {
            return Err(invalid_req(
                "funding_rebate_spread must be finite and non-negative",
            ));
        }
        if !self.recall_hazard.is_finite() || self.recall_hazard < 0.0 {
            return Err(invalid_req("recall_hazard must be finite and non-negative"));
        }
        if self
            .venue_buyin_slippage
            .iter()
            .any(|k| !k.is_finite() || *k < 0.0)
        {
            return Err(invalid_req(
                "venue_buyin_slippage must be finite and non-negative",
            ));
        }
        if !self.gap_risk_aversion.is_finite()
            || self.gap_risk_aversion < 0.0
            || !self.settlement_lag_years.is_finite()
            || self.settlement_lag_years < 0.0
            || self.gap_risk_aversion * self.settlement_lag_years >= 1.0
        {
            return Err(invalid_req(
                "gap_risk_aversion and settlement_lag_years must be >= 0 with gamma_gap * dt_settle < 1",
            ));
        }
        if !self.unhedged_equity_risk_premium.is_finite() || self.unhedged_equity_risk_premium < 0.0
        {
            return Err(invalid_req(
                "unhedged_equity_risk_premium must be finite and non-negative",
            ));
        }
        Ok(())
    }

    /// Evaluate piecewise-linear `q_borrow(t, m)` at time `t` and venue `m`.
    #[must_use]
    pub fn borrow_fee_at(&self, t: f64, venue: ChinaVenueRegime) -> f64 {
        let curve = interp_piecewise_linear(&self.borrow_fee_knots, t);
        (self.base_borrow_fee + curve) * self.venue_borrow_multipliers[venue.index()]
    }
}

/// Targeted convertible (`定向可转债`) lock-up, SOE/par reset floor, SZSE Arts. 14–16 freeze
/// windows, and SZSE Art. 41 M&A performance-shortfall 1.00-yuan repurchase specification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TargetedCbLockupRatchetSpec {
    /// Conversion lock-up end time `T_lock` in `[0, T]`.
    pub lockup_end_time: f64,
    /// Optional SASAC state-owned audited net asset per share (`BPS_SOE`) reset floor.
    pub soe_audited_bps: Option<f64>,
    /// Statutory par floor per share (must be `>= 1.00` RMB).
    pub statutory_par_floor: f64,
    /// Optional governance dilution cap limiting `R_new <= multiplier * R_initial` (`multiplier >= 1.0`).
    pub max_dilution_ratio_multiplier: Option<f64>,
    /// SZSE Art. 14 issuer non-call commitment freeze windows `(start_time, end_time)`.
    pub call_freeze_windows: Vec<(f64, f64)>,
    /// SZSE Art. 15–16 downward-reset blackout windows `(start_time, end_time)`.
    pub reset_freeze_windows: Vec<(f64, f64)>,
    /// Scheduled board reset observation dates in `(0, T)`.
    pub reset_observation_times: Vec<f64>,
    /// Spot-to-conversion-price ratio below which downward reset triggers (e.g. `0.85`).
    pub reset_trigger_multiplier: f64,
    /// Governance probability / propensity in `[0, 1]` of executing downward reset when triggered.
    pub reset_propensity: f64,
    /// SZSE Art. 41 M&A earn-out audit dates in `(0, T]`.
    pub mna_shortfall_audit_times: Vec<f64>,
    /// Audit probability `p_shortfall in [0, 1]` of M&A performance shortfall at each audit date.
    pub mna_shortfall_probability: f64,
    /// Mandatory bond cancellation fraction `phi_shortfall in [0, 1]` upon M&A shortfall.
    pub mna_shortfall_cancel_fraction: f64,
    /// Vendor lot size in 100-yuan bond units sharing the total `1.00` RMB repurchase price (`>= 1`).
    pub mna_lot_units: u64,
}

impl Default for TargetedCbLockupRatchetSpec {
    fn default() -> Self {
        Self {
            lockup_end_time: 0.5,
            soe_audited_bps: None,
            statutory_par_floor: 1.00,
            max_dilution_ratio_multiplier: None,
            call_freeze_windows: Vec::new(),
            reset_freeze_windows: Vec::new(),
            reset_observation_times: Vec::new(),
            reset_trigger_multiplier: 0.85,
            reset_propensity: 0.0,
            mna_shortfall_audit_times: Vec::new(),
            mna_shortfall_probability: 0.0,
            mna_shortfall_cancel_fraction: 0.0,
            mna_lot_units: 10_000,
        }
    }
}

impl TargetedCbLockupRatchetSpec {
    /// Validate statutory lock-up, `1.00`-yuan par floor, freeze windows, and Art. 41 parameters.
    pub fn validate(&self, maturity: f64) -> Result<(), CbPricingError> {
        if !self.lockup_end_time.is_finite()
            || self.lockup_end_time < 0.0
            || self.lockup_end_time > maturity + 1e-12
        {
            return Err(invalid_req("lockup_end_time must satisfy 0 <= T_lock <= T"));
        }
        if !self.statutory_par_floor.is_finite() || self.statutory_par_floor < 1.00 {
            return Err(invalid_req(
                "statutory_par_floor must be >= 1.00 RMB per share",
            ));
        }
        if let Some(bps) = self.soe_audited_bps
            && (!bps.is_finite() || bps < 0.0)
        {
            return Err(invalid_req(
                "soe_audited_bps must be finite and non-negative",
            ));
        }
        if let Some(mult) = self.max_dilution_ratio_multiplier
            && (!mult.is_finite() || mult < 1.0)
        {
            return Err(invalid_req("max_dilution_ratio_multiplier must be >= 1.0"));
        }
        for &(s, e) in self
            .call_freeze_windows
            .iter()
            .chain(self.reset_freeze_windows.iter())
        {
            if !s.is_finite() || !e.is_finite() || s < 0.0 || s > e || e > maturity + 1e-12 {
                return Err(invalid_req(
                    "call/reset freeze windows must satisfy 0 <= start <= end <= T",
                ));
            }
        }
        if self
            .reset_observation_times
            .iter()
            .any(|t| !t.is_finite() || *t <= 0.0 || *t > maturity + 1e-12)
        {
            return Err(invalid_req("reset_observation_times must lie in (0, T]"));
        }
        if !self.reset_trigger_multiplier.is_finite()
            || self.reset_trigger_multiplier <= 0.0
            || !self.reset_propensity.is_finite()
            || !(0.0..=1.0).contains(&self.reset_propensity)
        {
            return Err(invalid_req(
                "reset_trigger_multiplier must be > 0 and reset_propensity in [0, 1]",
            ));
        }
        if self
            .mna_shortfall_audit_times
            .iter()
            .any(|t| !t.is_finite() || *t <= 0.0 || *t > maturity + 1e-12)
        {
            return Err(invalid_req("mna_shortfall_audit_times must lie in (0, T]"));
        }
        if !self.mna_shortfall_probability.is_finite()
            || !(0.0..=1.0).contains(&self.mna_shortfall_probability)
            || !self.mna_shortfall_cancel_fraction.is_finite()
            || !(0.0..=1.0).contains(&self.mna_shortfall_cancel_fraction)
            || self.mna_lot_units == 0
        {
            return Err(invalid_req(
                "Art. 41 M&A shortfall probability/fraction must lie in [0, 1] with mna_lot_units >= 1",
            ));
        }
        Ok(())
    }

    /// Whether issuer call is frozen at time `t` under SZSE Guideline No. 15 Art. 14.
    #[must_use]
    pub fn is_call_frozen(&self, t: f64) -> bool {
        self.call_freeze_windows
            .iter()
            .any(|&(s, e)| t >= s - 1e-12 && t <= e + 1e-12)
    }

    /// Whether downward reset is frozen at time `t` under SZSE Guideline No. 15 Arts. 15–16.
    #[must_use]
    pub fn is_reset_frozen(&self, t: f64) -> bool {
        self.reset_freeze_windows
            .iter()
            .any(|&(s, e)| t >= s - 1e-12 && t <= e + 1e-12)
    }

    /// Statutory minimum downward-reset conversion price
    /// `max(VWAP_20, VWAP_1, BPS_SOE, par_floor, dilution_cap_floor)`.
    pub fn minimum_legal_reset_price(
        &self,
        initial_conv_price: f64,
        vwap_20d: f64,
        vwap_1d: f64,
    ) -> Result<f64, CbPricingError> {
        if !initial_conv_price.is_finite()
            || initial_conv_price < 1.00
            || !vwap_20d.is_finite()
            || vwap_20d <= 0.0
            || !vwap_1d.is_finite()
            || vwap_1d <= 0.0
            || !self.statutory_par_floor.is_finite()
            || self.statutory_par_floor < 1.00
        {
            return Err(invalid_req(
                "reset floor inputs must be finite and positive with statutory par >= 1.00",
            ));
        }
        let soe_floor = self.soe_audited_bps.unwrap_or(0.0);
        let dilution_floor = self
            .max_dilution_ratio_multiplier
            .map_or(0.0, |mult| initial_conv_price / mult);
        Ok(vwap_20d
            .max(vwap_1d)
            .max(soe_floor)
            .max(self.statutory_par_floor)
            .max(dilution_floor))
    }

    /// Apply SZSE Art. 15 downward-only reset subject to `minimum_legal_reset_price`.
    pub fn apply_downward_reset(
        &self,
        current_conv_price: f64,
        initial_conv_price: f64,
        vwap_20d: f64,
        vwap_1d: f64,
        proposed_price: f64,
    ) -> Result<f64, CbPricingError> {
        if !current_conv_price.is_finite()
            || current_conv_price < 1.00
            || !proposed_price.is_finite()
            || proposed_price <= 0.0
        {
            return Err(invalid_req(
                "current and proposed conversion prices must be finite and valid",
            ));
        }
        let legal_floor = self.minimum_legal_reset_price(initial_conv_price, vwap_20d, vwap_1d)?;
        Ok(proposed_price.max(legal_floor).min(current_conv_price))
    }
}

/// `20`-trading-day Parisian face-value / market-cap delisting cascade and NEEQ recovery rules.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DelistingCascadeSpec {
    /// Statutory daily close face-value delisting threshold (default `1.00` RMB).
    pub face_value_threshold: f64,
    /// Optional total market-capitalization delisting threshold in RMB (e.g. `500_000_000.0`).
    pub market_cap_threshold: Option<f64>,
    /// Total shares outstanding used to convert `market_cap_threshold` into a spot threshold.
    pub total_shares_outstanding: Option<f64>,
    /// Consecutive trading closes below threshold triggering mandatory delisting (default `20`).
    pub max_consecutive_days: usize,
    /// Optional spot threshold below which active boards migrate toward `RiskWarningSt (±5%)`.
    pub st_transition_spot: Option<f64>,
    /// Daily probability in `[0, 1]` of migrating into `RiskWarningSt` when `S < st_transition_spot`.
    pub st_daily_transition_prob: f64,
    /// Distressed bond-par recovery fraction upon NEEQ (`老三板`) delisting (`in [0, 1]`).
    pub neeq_recovery_rate: f64,
    /// Residual equity conversion-parity beta retained upon NEEQ delisting (`in [0, 1]`).
    pub neeq_equity_beta: f64,
}

impl Default for DelistingCascadeSpec {
    fn default() -> Self {
        Self {
            face_value_threshold: 1.00,
            market_cap_threshold: None,
            total_shares_outstanding: None,
            max_consecutive_days: 20,
            st_transition_spot: None,
            st_daily_transition_prob: 0.25,
            neeq_recovery_rate: 0.25,
            neeq_equity_beta: 0.30,
        }
    }
}

impl DelistingCascadeSpec {
    /// Validate delisting thresholds, Parisian day bound, and NEEQ recovery parameters.
    pub fn validate(&self) -> Result<(), CbPricingError> {
        if !self.face_value_threshold.is_finite() || self.face_value_threshold < 0.0 {
            return Err(invalid_req(
                "face_value_threshold must be finite and non-negative",
            ));
        }
        let _ = self.effective_spot_threshold()?;
        if self.max_consecutive_days == 0 || self.max_consecutive_days > 252 {
            return Err(invalid_req("max_consecutive_days must lie in 1..=252"));
        }
        if let Some(st_spot) = self.st_transition_spot
            && (!st_spot.is_finite() || st_spot <= 0.0)
        {
            return Err(invalid_req("st_transition_spot must be finite and > 0"));
        }
        if !self.st_daily_transition_prob.is_finite()
            || !(0.0..=1.0).contains(&self.st_daily_transition_prob)
        {
            return Err(invalid_req("st_daily_transition_prob must lie in [0, 1]"));
        }
        if !self.neeq_recovery_rate.is_finite()
            || !(0.0..=1.0).contains(&self.neeq_recovery_rate)
            || !self.neeq_equity_beta.is_finite()
            || !(0.0..=1.0).contains(&self.neeq_equity_beta)
        {
            return Err(invalid_req(
                "neeq_recovery_rate and neeq_equity_beta must lie in [0, 1]",
            ));
        }
        Ok(())
    }

    /// Effective spot price threshold combining `face_value_threshold` and `market_cap_threshold`.
    pub fn effective_spot_threshold(&self) -> Result<f64, CbPricingError> {
        match (self.market_cap_threshold, self.total_shares_outstanding) {
            (None, _) => Ok(self.face_value_threshold),
            (Some(mcap), Some(shares))
                if mcap.is_finite() && mcap >= 0.0 && shares.is_finite() && shares > 0.0 =>
            {
                Ok(self.face_value_threshold.max(mcap / shares))
            }
            (Some(_), _) => Err(invalid_req(
                "market_cap_threshold requires positive finite total_shares_outstanding",
            )),
        }
    }

    /// Terminal absorbing NEEQ (`老三板`) recovery value `V_NEEQ(S, g)`.
    #[must_use]
    pub fn neeq_recovery_value(
        &self,
        par_value: f64,
        conversion_ratio: f64,
        spot: f64,
        tier: CreditSuitabilityTier,
    ) -> f64 {
        let tier_haircut = match tier {
            CreditSuitabilityTier::Aaa => 1.00,
            CreditSuitabilityTier::AaPlus => 0.96,
            CreditSuitabilityTier::Aa => 0.92,
            CreditSuitabilityTier::AaMinus => 0.84,
            CreditSuitabilityTier::SubInstitutional => 0.72,
        };
        par_value * self.neeq_recovery_rate * tier_haircut
            + self.neeq_equity_beta * conversion_ratio * spot.max(0.0)
    }
}

/// Exact integer-Fen corporate action or SOE/par-floored conversion-price adjustment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExactCorporateActionFen {
    /// Cash dividend `D` in Fen (`P_new = P_old - D`, floored at statutory par `100` Fen).
    CashDividend { dividend_fen: i128 },
    /// Bonus share / split ratio `bonus_num / bonus_den` (`P_new = round(P_old / (1 + n))`).
    BonusOrSplit { bonus_num: i128, bonus_den: i128 },
    /// New share / rights issue `k = rate_num / rate_den` at `issue_price_fen`
    /// (`P_new = round((P_old + A * k) / (1 + k))`).
    NewShareIssue {
        rate_num: i128,
        rate_den: i128,
        issue_price_fen: i128,
    },
    /// Downward reset floored at `max(vwap_20d_fen, vwap_1d_fen, audited_bps_fen, par_floor_fen, 100)`.
    SoeFlooredDownwardReset {
        proposed_price_fen: i128,
        vwap_20d_fen: i128,
        vwap_1d_fen: i128,
        audited_bps_fen: i128,
        par_floor_fen: i128,
    },
}

/// Exact `i128` Fen conversion share delivery, CSDC odd-lot cash remainder, and SZSE Art. 41
/// mandatory `1.00`-yuan performance-shortfall bond repurchase decomposition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExactConversionSettlement {
    /// Surviving convertible principal settled, in integer Fen (`1 RMB = 100 Fen`).
    pub par_fen: i128,
    /// Effective conversion price per share in integer Fen (`>= 100` Fen statutory par floor).
    pub conv_price_fen: i128,
    /// Statutory integer shares delivered (`par_fen / conv_price_fen`).
    pub shares: i128,
    /// CSDC odd-lot cash remainder in Fen (`par_fen - shares * conv_price_fen`).
    pub odd_lot_fen: i128,
    /// Bond units repurchased and cancelled under SZSE Art. 41 M&A performance shortfall.
    pub repurchased_bonds: i128,
    /// Surviving convertible bond units converted into shares + odd-lot cash.
    pub surviving_bonds: i128,
    /// Cancelled bond principal in Fen (`repurchased_bonds * unit_par_fen`).
    pub cancelled_par_fen: i128,
    /// Nominal Art. 41 repurchase cash paid in Fen (`100` Fen = `1.00` RMB when `repurchased_bonds > 0`).
    pub nominal_repurchase_cash_fen: i128,
}

fn round_div_half_up_i128(num: i128, den: i128) -> Result<i128, CbPricingError> {
    if den <= 0 || num < 0 {
        return Err(invalid_req(
            "exact rational Fen rounding requires non-negative numerator and positive denominator",
        ));
    }
    let half = den / 2;
    let rem = num % den;
    let q = num / den;
    let round_up = if den % 2 == 0 {
        rem >= half
    } else {
        rem > half
    };
    if round_up {
        q.checked_add(1)
            .ok_or_else(|| invalid_req("i128 overflow in Fen rounding"))
    } else {
        Ok(q)
    }
}

fn ceil_div_i128(num: i128, den: i128) -> Result<i128, CbPricingError> {
    if den <= 0 || num < 0 {
        return Err(invalid_req(
            "ceiling division requires non-negative numerator and positive denominator",
        ));
    }
    if num == 0 {
        return Ok(0);
    }
    Ok((num - 1) / den + 1)
}

impl ExactConversionSettlement {
    /// Settle exact `par_fen` principal at `conv_price_fen` (`>= 100` Fen statutory par floor).
    pub fn from_par_and_price_fen(
        par_fen: i128,
        conv_price_fen: i128,
    ) -> Result<Self, CbPricingError> {
        if par_fen < 0 {
            return Err(invalid_req("par_fen must be non-negative"));
        }
        if conv_price_fen < 100 {
            return Err(invalid_req(
                "conv_price_fen must be >= 100 Fen (1.00 RMB statutory par floor)",
            ));
        }
        let shares = par_fen / conv_price_fen;
        let odd_lot_fen = par_fen - shares * conv_price_fen;
        Ok(Self {
            par_fen,
            conv_price_fen,
            shares,
            odd_lot_fen,
            repurchased_bonds: 0,
            surviving_bonds: if par_fen > 0 { 1 } else { 0 },
            cancelled_par_fen: 0,
            nominal_repurchase_cash_fen: 0,
        })
    }

    /// Settle `bonds` integer units of `unit_par_fen` each at `conv_price_fen` (`>= 100` Fen).
    pub fn from_bonds_fen(
        bonds: i128,
        unit_par_fen: i128,
        conv_price_fen: i128,
    ) -> Result<Self, CbPricingError> {
        if bonds < 0 || unit_par_fen <= 0 {
            return Err(invalid_req(
                "bonds must be >= 0 and unit_par_fen must be > 0",
            ));
        }
        if conv_price_fen < 100 {
            return Err(invalid_req(
                "conv_price_fen must be >= 100 Fen (1.00 RMB statutory par floor)",
            ));
        }
        let par_fen = bonds
            .checked_mul(unit_par_fen)
            .ok_or_else(|| invalid_req("i128 overflow computing par_fen"))?;
        let shares = par_fen / conv_price_fen;
        let odd_lot_fen = par_fen - shares * conv_price_fen;
        Ok(Self {
            par_fen,
            conv_price_fen,
            shares,
            odd_lot_fen,
            repurchased_bonds: 0,
            surviving_bonds: bonds,
            cancelled_par_fen: 0,
            nominal_repurchase_cash_fen: 0,
        })
    }

    /// Apply one corporate action or SOE/par-floored reset to `current_price_fen` in exact `i128`
    /// arithmetic, enforcing the statutory `100`-Fen (`1.00` RMB) par floor.
    pub fn apply_corporate_action_fen(
        current_price_fen: i128,
        action: ExactCorporateActionFen,
    ) -> Result<i128, CbPricingError> {
        if current_price_fen < 100 {
            return Err(invalid_req(
                "current_price_fen must satisfy >= 100 Fen statutory par floor",
            ));
        }
        let raw = match action {
            ExactCorporateActionFen::CashDividend { dividend_fen } => {
                if dividend_fen < 0 {
                    return Err(invalid_req("dividend_fen must be non-negative"));
                }
                current_price_fen
                    .checked_sub(dividend_fen)
                    .ok_or_else(|| invalid_req("i128 underflow in cash dividend adjustment"))?
            }
            ExactCorporateActionFen::BonusOrSplit {
                bonus_num,
                bonus_den,
            } => {
                if bonus_num < 0 || bonus_den <= 0 {
                    return Err(invalid_req("invalid bonus/split ratio"));
                }
                let num = current_price_fen
                    .checked_mul(bonus_den)
                    .ok_or_else(|| invalid_req("i128 overflow in bonus numerator"))?;
                let den = bonus_den
                    .checked_add(bonus_num)
                    .ok_or_else(|| invalid_req("i128 overflow in bonus denominator"))?;
                round_div_half_up_i128(num, den)?
            }
            ExactCorporateActionFen::NewShareIssue {
                rate_num,
                rate_den,
                issue_price_fen,
            } => {
                if rate_num < 0 || rate_den <= 0 || issue_price_fen <= 0 {
                    return Err(invalid_req("invalid new-share issue adjustment parameters"));
                }
                let term1 = current_price_fen
                    .checked_mul(rate_den)
                    .ok_or_else(|| invalid_req("i128 overflow in new-share adjustment"))?;
                let term2 = issue_price_fen
                    .checked_mul(rate_num)
                    .ok_or_else(|| invalid_req("i128 overflow in new-share adjustment"))?;
                let num = term1
                    .checked_add(term2)
                    .ok_or_else(|| invalid_req("i128 overflow in new-share numerator"))?;
                let den = rate_den
                    .checked_add(rate_num)
                    .ok_or_else(|| invalid_req("i128 overflow in new-share denominator"))?;
                round_div_half_up_i128(num, den)?
            }
            ExactCorporateActionFen::SoeFlooredDownwardReset {
                proposed_price_fen,
                vwap_20d_fen,
                vwap_1d_fen,
                audited_bps_fen,
                par_floor_fen,
            } => {
                if proposed_price_fen <= 0
                    || vwap_20d_fen <= 0
                    || vwap_1d_fen <= 0
                    || audited_bps_fen < 0
                    || par_floor_fen < 100
                {
                    return Err(invalid_req("invalid SOE-floored reset Fen inputs"));
                }
                let floor = vwap_20d_fen
                    .max(vwap_1d_fen)
                    .max(audited_bps_fen)
                    .max(par_floor_fen)
                    .max(100);
                proposed_price_fen.max(floor).min(current_price_fen)
            }
        };
        Ok(raw.max(100))
    }

    /// Sequentially apply a chain of corporate actions and resets in exact `i128` Fen arithmetic.
    pub fn apply_corporate_actions_fen(
        initial_price_fen: i128,
        actions: &[ExactCorporateActionFen],
    ) -> Result<i128, CbPricingError> {
        actions
            .iter()
            .copied()
            .try_fold(initial_price_fen, Self::apply_corporate_action_fen)
    }

    /// Decompose an M&A targeted convertible lot under SZSE Guideline No. 15 Art. 41 into
    /// mandatory `1.00`-RMB (`100`-Fen) repurchased-and-cancelled bonds and exact CSDC odd-lot
    /// conversion settlement on surviving bonds.
    pub fn with_art41_shortfall_fen(
        initial_bonds: i128,
        unit_par_fen: i128,
        conv_price_fen: i128,
        promised_profit_fen: i128,
        actual_profit_fen: i128,
        total_consideration_fen: i128,
    ) -> Result<Self, CbPricingError> {
        if initial_bonds < 0
            || unit_par_fen <= 0
            || promised_profit_fen <= 0
            || total_consideration_fen < 0
        {
            return Err(invalid_req(
                "invalid Art. 41 M&A shortfall settlement inputs",
            ));
        }
        if conv_price_fen < 100 {
            return Err(invalid_req(
                "conv_price_fen must be >= 100 Fen (1.00 RMB statutory par floor)",
            ));
        }
        let repurchased_bonds = if actual_profit_fen >= promised_profit_fen {
            0
        } else {
            let shortfall = promised_profit_fen
                .checked_sub(actual_profit_fen)
                .ok_or_else(|| invalid_req("i128 overflow in profit shortfall"))?;
            let comp_num = shortfall
                .checked_mul(total_consideration_fen)
                .ok_or_else(|| invalid_req("i128 overflow in Art. 41 compensation numerator"))?;
            let compensation_fen = ceil_div_i128(comp_num, promised_profit_fen)?;
            ceil_div_i128(compensation_fen, unit_par_fen)?.min(initial_bonds)
        };
        let surviving_bonds = initial_bonds - repurchased_bonds;
        let cancelled_par_fen = repurchased_bonds
            .checked_mul(unit_par_fen)
            .ok_or_else(|| invalid_req("i128 overflow in cancelled_par_fen"))?;
        let par_fen = surviving_bonds
            .checked_mul(unit_par_fen)
            .ok_or_else(|| invalid_req("i128 overflow in surviving par_fen"))?;
        let shares = par_fen / conv_price_fen;
        let odd_lot_fen = par_fen - shares * conv_price_fen;
        let nominal_repurchase_cash_fen = if repurchased_bonds > 0 { 100 } else { 0 };
        Ok(Self {
            par_fen,
            conv_price_fen,
            shares,
            odd_lot_fen,
            repurchased_bonds,
            surviving_bonds,
            cancelled_par_fen,
            nominal_repurchase_cash_fen,
        })
    }

    /// Check exact CSDC Fen conservation `shares * conv_price_fen + odd_lot_fen == par_fen`
    /// and strict remainder bounds `0 <= odd_lot_fen < conv_price_fen`.
    #[must_use]
    pub const fn is_conserved(&self) -> bool {
        if self.conv_price_fen < 100
            || self.odd_lot_fen < 0
            || self.odd_lot_fen >= self.conv_price_fen
        {
            return false;
        }
        match self.shares.checked_mul(self.conv_price_fen) {
            Some(prod) => match prod.checked_add(self.odd_lot_fen) {
                Some(sum) => sum == self.par_fen,
                None => false,
            },
            None => false,
        }
    }
}

/// Complete problem specification for `solve_regime_delisting_lending_pide`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RegimeDelistingLendingPideSpec {
    /// Current underlying spot price `S_0 > 0` in RMB.
    pub spot: f64,
    /// Remaining time to maturity `T > 0` in years.
    pub maturity: f64,
    /// Face value per bond unit in RMB (default `100.0`).
    pub par_value: f64,
    /// Maturity redemption cash amount per bond unit (including final coupon if combined).
    pub redemption_value: f64,
    /// Initial conversion price `P_conv >= 1.00` RMB per share.
    pub initial_conversion_price: f64,
    /// Continuous coupon accrual rate `c >= 0` as annual fraction of `par_value`.
    pub coupon_rate: f64,
    /// Optional discrete coupon payment schedule `(time_years, cash_per_unit)`.
    pub coupon_schedule: Vec<(f64, f64)>,
    /// Base risk-free rate `r` (annual continuously compounded).
    pub risk_free_rate: f64,
    /// Optional piecewise-linear short-rate curve `r(t)` knots `(time_years, rate)`.
    pub rate_curve_knots: Vec<(f64, f64)>,
    /// Continuous equity dividend yield `q_div >= 0`.
    pub dividend_yield: f64,
    /// Unclipped underlying diffusive volatility `sigma > 0`.
    pub base_volatility: f64,
    /// Optional Merton or Kou jump law (clipped per venue to `[ln(1 - b_m), ln(1 + b_m)]`).
    pub jump_model: Option<CcbJumpModel>,
    /// Number of quadrature bins used to discretize `jump_model` (`>= 5`).
    pub jump_quadrature_nodes: usize,
    /// Initial listing venue regime `m_0`.
    pub initial_venue: ChinaVenueRegime,
    /// Initial credit suitability tier `g_0`.
    pub initial_rating: CreditSuitabilityTier,
    /// Initial consecutive trading days below delisting threshold `c_{par,0} in 0..=D_max`.
    pub initial_parisian_days: usize,
    /// Solve all five [`CreditSuitabilityTier`] slices even when `rating_generator` is zero.
    pub enable_all_ratings: bool,
    /// Optional issuer soft-call cash redemption price (e.g. `Some(100.5)`).
    pub soft_call_price: Option<f64>,
    /// Soft-call trigger threshold as multiple of active conversion price (default `1.30`).
    pub soft_call_trigger_ratio: f64,
    /// Soft-call protection end time in years (default `0.5`).
    pub soft_call_start_time: f64,
    /// Optional contractual holder conditional-put cash price (e.g. `Some(100.5)`).
    pub conditional_put_price: Option<f64>,
    /// Conditional-put trigger threshold as multiple of active conversion price (default `0.70`).
    pub conditional_put_trigger_ratio: f64,
    /// Conditional-put window start time in years.
    pub conditional_put_start_time: f64,
    /// Reference spot `S_ref` for state-dependent credit hazard (defaults to `initial_conversion_price`).
    pub credit_reference_spot: Option<f64>,
    /// Credit hazard, `AA-` suitability cliff, and rating-migration specification.
    pub credit: CreditSuitabilitySpec,
    /// Post-July-2024 securities-lending and `T+1` settlement friction specification.
    pub lending: SecuritiesLendingFrictionSpec,
    /// Targeted CB lock-up, SOE/par reset floor, freeze windows, and Art. 41 M&A shortfall rules.
    pub lockup_ratchet: TargetedCbLockupRatchetSpec,
    /// Parisian `20`-day delisting clock and NEEQ recovery specification.
    pub delisting: DelistingCascadeSpec,
    /// Nonlinear HJB solver algorithm (`HowardPolicyIteration` or `PicardFixedPoint`).
    pub solver_mode: NonlinearHjbSolverMode,
    /// Number of uniform log-spot grid nodes (`>= 31`).
    pub spot_grid_nodes: usize,
    /// Number of trading-day monitoring steps across `(0, T]` (`>= 1`).
    pub trading_days: usize,
    /// Number of Rannacher implicit-Euler startup steps (`theta = 1.0`).
    pub rannacher_steps: usize,
    /// Complementarity residual convergence tolerance for Howard / Picard iterations.
    pub policy_tolerance: f64,
    /// Maximum nonlinear iterations per time slice.
    pub max_nonlinear_iterations: usize,
    /// Compute linearized active-policy sensitivities (`RegimeDelistingLendingGreeks`).
    pub compute_greeks: bool,
}

impl Default for RegimeDelistingLendingPideSpec {
    fn default() -> Self {
        Self {
            spot: 10.0,
            maturity: 1.0,
            par_value: 100.0,
            redemption_value: 106.0,
            initial_conversion_price: 10.0,
            coupon_rate: 0.015,
            coupon_schedule: Vec::new(),
            risk_free_rate: 0.022,
            rate_curve_knots: Vec::new(),
            dividend_yield: 0.01,
            base_volatility: 0.28,
            jump_model: None,
            jump_quadrature_nodes: 31,
            initial_venue: ChinaVenueRegime::MainBoard,
            initial_rating: CreditSuitabilityTier::Aa,
            initial_parisian_days: 0,
            enable_all_ratings: false,
            soft_call_price: None,
            soft_call_trigger_ratio: 1.30,
            soft_call_start_time: 0.5,
            conditional_put_price: None,
            conditional_put_trigger_ratio: 0.70,
            conditional_put_start_time: 0.5,
            credit_reference_spot: None,
            credit: CreditSuitabilitySpec::default(),
            lending: SecuritiesLendingFrictionSpec::default(),
            lockup_ratchet: TargetedCbLockupRatchetSpec::default(),
            delisting: DelistingCascadeSpec::default(),
            solver_mode: NonlinearHjbSolverMode::HowardPolicyIteration,
            spot_grid_nodes: 121,
            trading_days: 126,
            rannacher_steps: 2,
            policy_tolerance: 1e-12,
            max_nonlinear_iterations: 400,
            compute_greeks: true,
        }
    }
}

impl RegimeDelistingLendingPideSpec {
    /// Validate all statutory, market, contractual, and numerical grid parameters.
    pub fn validate(&self) -> Result<(), CbPricingError> {
        if !self.spot.is_finite() || self.spot <= 0.0 {
            return Err(invalid_req("spot must be finite and positive"));
        }
        if !self.maturity.is_finite() || self.maturity <= 0.0 {
            return Err(invalid_req("maturity must be finite and positive"));
        }
        if !self.par_value.is_finite()
            || self.par_value <= 0.0
            || !self.redemption_value.is_finite()
            || self.redemption_value <= 0.0
        {
            return Err(invalid_req(
                "par_value and redemption_value must be finite and positive",
            ));
        }
        if !self.initial_conversion_price.is_finite() || self.initial_conversion_price < 1.00 {
            return Err(invalid_req(
                "initial_conversion_price must be >= 1.00 RMB (statutory par floor)",
            ));
        }
        if self.initial_conversion_price < self.lockup_ratchet.statutory_par_floor - 1e-12 {
            return Err(invalid_req(
                "initial_conversion_price must be >= lockup_ratchet.statutory_par_floor",
            ));
        }
        if !self.coupon_rate.is_finite() || self.coupon_rate < 0.0 {
            return Err(invalid_req("coupon_rate must be finite and non-negative"));
        }
        if self.coupon_schedule.iter().any(|(t, c)| {
            !t.is_finite() || *t <= 0.0 || *t > self.maturity + 1e-12 || !c.is_finite() || *c < 0.0
        }) {
            return Err(invalid_req("invalid coupon_schedule times or amounts"));
        }
        if !self.risk_free_rate.is_finite()
            || !self.dividend_yield.is_finite()
            || self.dividend_yield < 0.0
        {
            return Err(invalid_req(
                "risk_free_rate must be finite and dividend_yield >= 0",
            ));
        }
        if self
            .rate_curve_knots
            .iter()
            .any(|(t, r)| !t.is_finite() || *t < 0.0 || !r.is_finite())
            || self.rate_curve_knots.windows(2).any(|w| w[1].0 <= w[0].0)
        {
            return Err(invalid_req(
                "rate_curve_knots must have strictly increasing non-negative times and finite rates",
            ));
        }
        if !self.base_volatility.is_finite() || self.base_volatility <= 0.0 {
            return Err(invalid_req("base_volatility must be finite and positive"));
        }
        if self.jump_quadrature_nodes < 5 || self.jump_quadrature_nodes > 4097 {
            return Err(invalid_req("jump_quadrature_nodes must lie in 5..=4097"));
        }
        if let Some(jm) = self.jump_model {
            validate_jump_model(jm)?;
        }
        self.credit.validate(self.maturity)?;
        self.lending.validate()?;
        self.lockup_ratchet.validate(self.maturity)?;
        self.delisting.validate()?;
        if self.initial_parisian_days > self.delisting.max_consecutive_days {
            return Err(invalid_req(
                "initial_parisian_days cannot exceed delisting.max_consecutive_days",
            ));
        }
        if let Some(call_px) = self.soft_call_price
            && (!call_px.is_finite()
                || call_px <= 0.0
                || !self.soft_call_trigger_ratio.is_finite()
                || self.soft_call_trigger_ratio <= 0.0
                || !self.soft_call_start_time.is_finite()
                || self.soft_call_start_time < 0.0)
        {
            return Err(invalid_req("invalid soft-call parameters"));
        }
        if let Some(put_px) = self.conditional_put_price
            && (!put_px.is_finite()
                || put_px <= 0.0
                || !self.conditional_put_trigger_ratio.is_finite()
                || self.conditional_put_trigger_ratio <= 0.0
                || !self.conditional_put_start_time.is_finite()
                || self.conditional_put_start_time < 0.0)
        {
            return Err(invalid_req("invalid conditional-put parameters"));
        }
        if let Some(s_ref) = self.credit_reference_spot
            && (!s_ref.is_finite() || s_ref <= 0.0)
        {
            return Err(invalid_req(
                "credit_reference_spot must be finite and positive",
            ));
        }
        if self.spot_grid_nodes < 31 || self.spot_grid_nodes > 8193 {
            return Err(invalid_req("spot_grid_nodes must lie in 31..=8193"));
        }
        if self.trading_days == 0 || self.trading_days > 10_000 {
            return Err(invalid_req("trading_days must lie in 1..=10000"));
        }
        if !self.policy_tolerance.is_finite()
            || !(1e-14..=1e-4).contains(&self.policy_tolerance)
            || self.max_nonlinear_iterations < 5
        {
            return Err(invalid_req(
                "policy_tolerance must lie in [1e-14, 1e-4] and max_nonlinear_iterations >= 5",
            ));
        }
        Ok(())
    }
}

/// Exact linearized active-policy sensitivities at the converged Howard / Picard solution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RegimeDelistingLendingGreeks {
    /// First-order equity sensitivity `dV / dS_0`.
    pub delta: f64,
    /// Second-order equity convexity `d^2V / dS_0^2`.
    pub gamma: f64,
    /// Price change for a `+1 bp` (`+1e-4`) parallel shift in `q_borrow`: `1e-4 * dV / dq_borrow`.
    pub borrow_fee_dv01: f64,
    /// Raw sensitivity to annual stock-loan recall hazard: `dV / d(lambda_recall)`.
    pub recall_hazard_sensitivity: f64,
    /// Price change for a `+1 bp` (`+1e-4`) parallel shift in credit hazard `lambda_d`: `1e-4 * dV / d(lambda_d)`.
    pub credit_spread_cs01: f64,
}

impl RegimeDelistingLendingGreeks {
    /// Raw per-unit borrow fee derivative `dV / dq_borrow`.
    #[must_use]
    pub fn borrow_fee_sensitivity(&self) -> f64 {
        self.borrow_fee_dv01 * 1e4
    }

    /// Raw per-unit parallel credit hazard derivative `dV / d(lambda_d)`.
    #[must_use]
    pub fn credit_spread_sensitivity(&self) -> f64 {
        self.credit_spread_cs01 * 1e4
    }
}

/// Valuation, Parisian delisting ladder, exact Fen settlement, and solver diagnostics report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RegimeDelistingLendingReport {
    /// Model clean/total value at `(S_0, initial_venue, initial_rating, initial_parisian_days)`.
    pub value: f64,
    /// Linearized active-policy sensitivities without finite-difference grid noise.
    pub greeks: RegimeDelistingLendingGreeks,
    /// Values `V(0, S_0, m_0, g_0, c_par)` across all `c_par in 0..=max_consecutive_days`.
    pub parisian_clock_values: Vec<f64>,
    /// Terminal absorbing NEEQ (`老三板`) recovery value `V_NEEQ(S_0, g_0)`.
    pub neeq_delisted_value: f64,
    /// Defaultable straight-bond floor (conversion, calls, resets, and puts disabled) at initial state.
    pub straight_bond_floor: f64,
    /// Immediate conversion parity `(par_value / initial_conversion_price) * spot`.
    pub parity_value: f64,
    /// Venue-clipped intraday diffusion volatility `sigma_{m_0}`.
    pub effective_venue_volatility: f64,
    /// Venue-clipped jump martingale compensator `kappa_{m_0}`.
    pub clipped_jump_compensator: f64,
    /// Statutory integer-share and CSDC odd-lot Fen settlement for one initial bond unit.
    pub exact_initial_settlement: ExactConversionSettlement,
    /// Total tridiagonal linear solves executed across the primal rollback.
    pub total_linear_solves: usize,
    /// Total nonlinear Howard/Picard iterations executed across the primal rollback.
    pub total_nonlinear_iterations: usize,
    /// Maximum discrete LCP complementarity residual across all time steps and slices.
    pub max_complementarity_residual: f64,
}

fn validate_jump_model(model: CcbJumpModel) -> Result<(), CbPricingError> {
    match model {
        CcbJumpModel::Merton {
            lambda,
            mu_j,
            sigma_j,
        } => {
            if !lambda.is_finite()
                || lambda < 0.0
                || !mu_j.is_finite()
                || !sigma_j.is_finite()
                || sigma_j < 0.0
            {
                return Err(invalid_req("invalid Merton jump parameters"));
            }
        }
        CcbJumpModel::Kou {
            lambda,
            p_up,
            eta_up,
            eta_down,
        } => {
            if !lambda.is_finite()
                || lambda < 0.0
                || !p_up.is_finite()
                || !(0.0..=1.0).contains(&p_up)
                || !eta_up.is_finite()
                || eta_up <= 1.0
                || !eta_down.is_finite()
                || eta_down <= 0.0
            {
                return Err(invalid_req(
                    "Kou jump parameters require lambda >= 0, p_up in [0, 1], eta_up > 1, eta_down > 0",
                ));
            }
        }
    }
    Ok(())
}

fn interp_piecewise_linear(knots: &[(f64, f64)], t: f64) -> f64 {
    if knots.is_empty() {
        return 0.0;
    }
    if t <= knots[0].0 {
        return knots[0].1;
    }
    let last = knots[knots.len() - 1];
    if t >= last.0 {
        return last.1;
    }
    let hi = knots.partition_point(|&(kt, _)| kt < t);
    let (t0, v0) = knots[hi - 1];
    let (t1, v1) = knots[hi];
    v0 + (t - t0) / (t1 - t0) * (v1 - v0)
}

fn norm_pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

/// Exact variance-matched diffusion volatility of a daily Gaussian return winsorized to
/// `[ln(1 - b_m), ln(1 + b_m)]`.
fn winsorized_venue_volatility(sigma: f64, dt_day: f64, venue: ChinaVenueRegime) -> f64 {
    let Some((z_min, z_max)) = venue.log_return_band() else {
        return 0.0;
    };
    let s = sigma * dt_day.max(1e-8).sqrt();
    if s <= 1e-14 {
        return sigma;
    }
    let a = z_min / s;
    let b = z_max / s;
    let cdf_a = ql_math::norm_cdf(a);
    let cdf_b = ql_math::norm_cdf(b);
    let second_moment = z_min * z_min * cdf_a
        + s * s * ((cdf_b - cdf_a) - b * norm_pdf(b) + a * norm_pdf(a))
        + z_max * z_max * (1.0 - cdf_b);
    (second_moment / dt_day.max(1e-8))
        .max(1e-12)
        .sqrt()
        .min(sigma)
}

#[derive(Clone, Debug)]
struct UnclippedJumpBin {
    log_jump: f64,
    prob: f64,
}

fn build_unclipped_jump_bins(
    model: Option<CcbJumpModel>,
    nodes: usize,
) -> (f64, Vec<UnclippedJumpBin>) {
    let Some(model) = model else {
        return (0.0, Vec::new());
    };
    match model {
        CcbJumpModel::Merton {
            lambda,
            mu_j,
            sigma_j,
        } => {
            if lambda == 0.0 {
                return (0.0, Vec::new());
            }
            if sigma_j <= 1e-14 {
                return (
                    lambda,
                    vec![UnclippedJumpBin {
                        log_jump: mu_j,
                        prob: 1.0,
                    }],
                );
            }
            let width = 4.5 * sigma_j;
            let mut bins = Vec::with_capacity(nodes);
            let mut total_p = 0.0;
            for k in 0..nodes {
                let lo = if k == 0 {
                    f64::NEG_INFINITY
                } else {
                    mu_j - width + 2.0 * width * (k - 1) as f64 / (nodes - 2).max(1) as f64
                };
                let hi = if k + 1 == nodes {
                    f64::INFINITY
                } else {
                    mu_j - width + 2.0 * width * k as f64 / (nodes - 2).max(1) as f64
                };
                let z_lo = (lo - mu_j) / sigma_j;
                let z_hi = (hi - mu_j) / sigma_j;
                let p = ql_math::norm_cdf(z_hi) - ql_math::norm_cdf(z_lo);
                if p > 1e-16 {
                    let cond_mean = mu_j + sigma_j * (norm_pdf(z_lo) - norm_pdf(z_hi)) / p;
                    bins.push(UnclippedJumpBin {
                        log_jump: cond_mean,
                        prob: p,
                    });
                    total_p += p;
                }
            }
            for b in &mut bins {
                b.prob /= total_p;
            }
            (lambda, bins)
        }
        CcbJumpModel::Kou {
            lambda,
            p_up,
            eta_up,
            eta_down,
        } => {
            if lambda == 0.0 {
                return (0.0, Vec::new());
            }
            let half = (nodes / 2).max(2);
            let mut bins = Vec::with_capacity(half * 2);
            let mut total_p = 0.0;
            for (eta, sign, branch_w) in [(eta_up, 1.0, p_up), (eta_down, -1.0, 1.0 - p_up)] {
                if branch_w <= 0.0 {
                    continue;
                }
                let max_u = 18.0 / eta;
                for k in 0..half {
                    let u0 = max_u * k as f64 / half as f64;
                    let u1 = if k + 1 == half {
                        f64::INFINITY
                    } else {
                        max_u * (k + 1) as f64 / half as f64
                    };
                    let exp0 = (-eta * u0).exp();
                    let exp1 = if u1.is_infinite() {
                        0.0
                    } else {
                        (-eta * u1).exp()
                    };
                    let p_local = exp0 - exp1;
                    let p = branch_w * p_local;
                    if p > 1e-16 {
                        let mean_u = if u1.is_infinite() {
                            u0 + 1.0 / eta
                        } else {
                            ((u0 + 1.0 / eta) * exp0 - (u1 + 1.0 / eta) * exp1) / p_local
                        };
                        bins.push(UnclippedJumpBin {
                            log_jump: sign * mean_u,
                            prob: p,
                        });
                        total_p += p;
                    }
                }
            }
            for b in &mut bins {
                b.prob /= total_p;
            }
            (lambda, bins)
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct GridJumpStencil {
    offset: isize,
    weight_hi: f64,
    exp_jump: f64,
    prob: f64,
}

#[derive(Clone, Debug)]
struct PreparedVenueKernel {
    sigma_m: f64,
    jump_lambda: f64,
    jump_compensator: f64,
    jump_stencils: Vec<GridJumpStencil>,
}

fn prepare_venue_kernel(
    venue: ChinaVenueRegime,
    base_vol: f64,
    dt_day: f64,
    dy: f64,
    jump_lambda: f64,
    raw_bins: &[UnclippedJumpBin],
) -> PreparedVenueKernel {
    let sigma_m = winsorized_venue_volatility(base_vol, dt_day, venue);
    let Some((z_min, z_max)) = venue.log_return_band() else {
        return PreparedVenueKernel {
            sigma_m: 0.0,
            jump_lambda: 0.0,
            jump_compensator: 0.0,
            jump_stencils: Vec::new(),
        };
    };
    if jump_lambda <= 0.0 || raw_bins.is_empty() {
        return PreparedVenueKernel {
            sigma_m,
            jump_lambda: 0.0,
            jump_compensator: 0.0,
            jump_stencils: Vec::new(),
        };
    }
    let denom = dy.exp_m1();
    let mut jump_compensator = 0.0;
    let mut stencils = Vec::with_capacity(raw_bins.len());
    for bin in raw_bins {
        let z_clip = bin.log_jump.clamp(z_min, z_max);
        let exp_j = z_clip.exp();
        jump_compensator += bin.prob * z_clip.exp_m1();
        let scaled = z_clip / dy;
        let offset = scaled.floor() as isize;
        let rem = z_clip - (offset as f64) * dy;
        let weight_hi = (rem.exp_m1() / denom).clamp(0.0, 1.0);
        stencils.push(GridJumpStencil {
            offset,
            weight_hi,
            exp_jump: exp_j,
            prob: bin.prob,
        });
    }
    PreparedVenueKernel {
        sigma_m,
        jump_lambda,
        jump_compensator,
        jump_stencils: stencils,
    }
}

fn eval_jump_integral<T: Real>(
    u: &[T],
    spots: &[f64],
    stencils: &[GridJumpStencil],
    conv_ratio: f64,
    out: &mut [T],
) {
    let n = u.len();
    for (i, slot) in out.iter_mut().enumerate() {
        let mut acc = T::zero();
        let s_i = spots[i];
        for st in stencils {
            let j0 = i as isize + st.offset;
            let val = if j0 < 0 {
                u[0]
            } else if (j0 as usize) + 1 >= n {
                let target_s = s_i * st.exp_jump;
                let slope = (u[n - 1] - u[n - 2]) / (spots[n - 1] - spots[n - 2]);
                let slope_clamped = if slope.val() > 0.0 {
                    slope
                } else {
                    T::from_f64(conv_ratio)
                };
                u[n - 1] + slope_clamped * (target_s - spots[n - 1])
            } else {
                let idx = j0 as usize;
                u[idx] * (1.0 - st.weight_hi) + u[idx + 1] * st.weight_hi
            };
            acc += val * st.prob;
        }
        *slot = acc;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ObstacleAction {
    Hold,
    Lower,
    Upper,
}

#[derive(Clone, Debug)]
struct FrozenSlicePolicy {
    obstacle: Vec<ObstacleAction>,
    delta_pos: Vec<bool>,
    gamma_pos: Vec<bool>,
    delta_pos_prev: Vec<bool>,
    gamma_pos_prev: Vec<bool>,
}

/// Solve tridiagonal system `lo[i] * x[i-1] + diag[i] * x[i] + hi[i] * x[i+1] = rhs[i]`.
fn solve_tridiagonal<T: Real>(
    lo: &[T],
    diag: &[T],
    hi: &[T],
    rhs: &[T],
    c_scratch: &mut [T],
    d_scratch: &mut [T],
    out: &mut [T],
) {
    let n = diag.len();
    c_scratch[0] = hi[0] / diag[0];
    d_scratch[0] = rhs[0] / diag[0];
    for i in 1..n {
        let denom = diag[i] - lo[i] * c_scratch[i - 1];
        c_scratch[i] = if i + 1 < n { hi[i] / denom } else { T::zero() };
        d_scratch[i] = (rhs[i] - lo[i] * d_scratch[i - 1]) / denom;
    }
    out[n - 1] = d_scratch[n - 1];
    for i in (0..n - 1).rev() {
        out[i] = d_scratch[i] - c_scratch[i] * out[i + 1];
    }
}

#[derive(Clone, Copy)]
struct LendingRegimeScalar<T: Real> {
    lambda_eff: T,
    gap_factor: f64,
}

fn compute_lending_scalar<T: Real>(
    spec: &SecuritiesLendingFrictionSpec,
    t: f64,
    venue: ChinaVenueRegime,
    mu_short: Option<f64>,
    q_borrow_shift: T,
    recall_hazard: T,
) -> LendingRegimeScalar<T> {
    let unhedged = T::from_f64(spec.unhedged_equity_risk_premium);
    let lambda_eff = match mu_short {
        None => unhedged,
        Some(mu) => {
            let v_idx = venue.index();
            let q_b = T::from_f64(spec.borrow_fee_at(t, venue))
                + q_borrow_shift * spec.venue_borrow_multipliers[v_idx];
            let fund = T::from_f64(mu * spec.funding_rebate_spread);
            let recall = recall_hazard * spec.venue_buyin_slippage[v_idx];
            let short_cost = q_b + fund + recall;
            if spec.unhedged_equity_risk_premium > 0.0 && short_cost.val() > unhedged.val() {
                unhedged
            } else {
                short_cost
            }
        }
    };
    LendingRegimeScalar {
        lambda_eff,
        gap_factor: spec.gap_risk_aversion * spec.settlement_lag_years,
    }
}

#[allow(clippy::too_many_arguments)]
fn spatial_row_coeffs<T: Real>(
    i: usize,
    n_x: usize,
    dy: f64,
    sigma_m: f64,
    r_t: T,
    q_div: f64,
    lambda_d_i: T,
    eta_eq: f64,
    suit_spread: f64,
    jump_lambda: f64,
    jump_comp: f64,
    rating_diag_out: f64,
    lending: LendingRegimeScalar<T>,
    d_active: bool,
    g_active: bool,
) -> (T, T, T) {
    let rho = r_t + lambda_d_i + T::from_f64(suit_spread + jump_lambda + rating_diag_out);
    if i == 0 {
        return (T::zero(), -rho, T::zero());
    }
    let mu_0 = r_t - T::from_f64(q_div + jump_lambda * jump_comp) + lambda_d_i * eta_eq;
    if i + 1 == n_x {
        // Asymptotic linear-in-S upper boundary (d^2 V / dS^2 = 0 => V_yy = V_y):
        let drift_hi = mu_0
            - if d_active {
                lending.lambda_eff
            } else {
                T::zero()
            };
        if drift_hi.val() >= 0.0 {
            let c = drift_hi / dy;
            return (-c, c - rho, T::zero());
        } else {
            return (T::zero(), -rho, T::zero());
        }
    }
    let gap_mult = if d_active && g_active {
        1.0 - lending.gap_factor
    } else {
        1.0
    };
    let a = 0.5 * sigma_m * sigma_m * gap_mult;
    let b_base = mu_0 - T::from_f64(a);
    let inv_dy2 = 1.0 / (dy * dy);
    let inv_2dy = 0.5 / dy;
    let inv_dy = 1.0 / dy;

    // Base advection-diffusion with Scharfetter-Gummel / Peclet upwind guard:
    let (mut w_lo, mut w_hi) = if b_base.val().abs() * dy <= 2.0 * a {
        (
            T::from_f64(a * inv_dy2) - b_base * inv_2dy,
            T::from_f64(a * inv_dy2) + b_base * inv_2dy,
        )
    } else if b_base.val() >= 0.0 {
        (
            T::from_f64(a * inv_dy2),
            T::from_f64(a * inv_dy2) + b_base * inv_dy,
        )
    } else {
        (
            T::from_f64(a * inv_dy2) - b_base * inv_dy,
            T::from_f64(a * inv_dy2),
        )
    };

    // Nonlinear short-lending drift -d_i * Lambda_eff * dV/dy (central when M-matrix preserved, else upwind):
    if d_active {
        if lending.lambda_eff.val() * inv_2dy <= w_hi.val() {
            w_lo += lending.lambda_eff * inv_2dy;
            w_hi -= lending.lambda_eff * inv_2dy;
        } else {
            w_lo += lending.lambda_eff * inv_dy;
        }
    }
    let diag = -(w_lo + w_hi + rho);
    (w_lo, diag, w_hi)
}

fn extract_derivative_signs(u: &[f64], dy: f64, delta_pos: &mut [bool], gamma_pos: &mut [bool]) {
    let n = u.len();
    let inv_2dy = 0.5 / dy;
    let inv_dy2 = 1.0 / (dy * dy);
    delta_pos[0] = (u[1] - u[0]) > 0.0;
    gamma_pos[0] = false;
    for i in 1..n - 1 {
        let vy = (u[i + 1] - u[i - 1]) * inv_2dy;
        let vyy = (u[i + 1] - 2.0 * u[i] + u[i - 1]) * inv_dy2;
        let dp = vy > 0.0;
        delta_pos[i] = dp;
        gamma_pos[i] = dp && (vyy - vy > 0.0);
    }
    delta_pos[n - 1] = (u[n - 1] - u[n - 2]) > 0.0;
    gamma_pos[n - 1] = false;
}

/// Evaluate variation-diminishing `C^2` cubic B-spline `(s(y0), s'(y0), s''(y0))` on a uniform
/// `y`-grid. Strictly non-negative weights preserve all discrete comparison-principle and
/// Parisian monotonicity invariants without Gibbs oscillation across barrier cliffs.
fn eval_natural_cubic_spline<T: Real>(y_min: f64, dy: f64, values: &[T], y0: f64) -> (T, T, T) {
    let n = values.len();
    let get_node = |idx: isize| -> T {
        if idx < 0 {
            values[0] * 2.0 - values[1]
        } else if (idx as usize) >= n {
            let last = values[n - 1];
            let prev = values[n - 2];
            last + (last - prev) * ((idx as usize - (n - 1)) as f64)
        } else {
            values[idx as usize]
        }
    };
    let u = ((y0 - y_min) / dy).clamp(0.0, (n - 1) as f64 - 1e-12);
    let k = u.floor() as isize;
    let t = u - (k as f64);
    let omt = 1.0 - t;

    let v_m1 = get_node(k - 1);
    let v_0 = get_node(k);
    let v_1 = get_node(k + 1);
    let v_2 = get_node(k + 2);

    let w_m1 = (omt * omt * omt) / 6.0;
    let w_0 = (3.0 * t * t * t - 6.0 * t * t + 4.0) / 6.0;
    let w_1 = (-3.0 * t * t * t + 3.0 * t * t + 3.0 * t + 1.0) / 6.0;
    let w_2 = (t * t * t) / 6.0;

    let val = v_m1 * w_m1 + v_0 * w_0 + v_1 * w_1 + v_2 * w_2;

    let dw_m1 = -0.5 * omt * omt;
    let dw_0 = 0.5 * (3.0 * t * t - 4.0 * t);
    let dw_1 = 0.5 * (-3.0 * t * t + 2.0 * t + 1.0);
    let dw_2 = 0.5 * t * t;
    let d1 = (v_m1 * dw_m1 + v_0 * dw_0 + v_1 * dw_1 + v_2 * dw_2) / dy;

    let d2w_m1 = omt;
    let d2w_0 = 3.0 * t - 2.0;
    let d2w_1 = 1.0 - 3.0 * t;
    let d2w_2 = t;
    let d2 = (v_m1 * d2w_m1 + v_0 * d2w_0 + v_1 * d2w_1 + v_2 * d2w_2) / (dy * dy);

    (val, d1, d2)
}

#[derive(Clone)]
struct PreparedProblem {
    n_x: usize,
    y_min: f64,
    dy: f64,
    spots: Vec<f64>,
    venues: Vec<ChinaVenueRegime>,
    venue_kernels: Vec<PreparedVenueKernel>,
    ratings: Vec<CreditSuitabilityTier>,
    d_max: usize,
    reset_prices: Vec<f64>,
    delist_spot: f64,
    mu_short: Option<f64>,
    s_credit_ref: f64,
    step_times: Vec<f64>,
    step_thetas: Vec<f64>,
    step_is_day_close: Vec<bool>,
    step_discrete_coupon: Vec<f64>,
    step_is_audit: Vec<bool>,
    step_is_reset: Vec<bool>,
}

impl PreparedProblem {
    fn slice_count(&self) -> usize {
        self.reset_prices.len() * self.venues.len() * self.ratings.len() * self.d_max
    }

    #[inline]
    fn slice_index(&self, r_idx: usize, v_idx: usize, g_idx: usize, c_par: usize) -> usize {
        (((r_idx * self.venues.len() + v_idx) * self.ratings.len() + g_idx) * self.d_max) + c_par
    }
}

fn prepare_problem(
    spec: &RegimeDelistingLendingPideSpec,
) -> Result<PreparedProblem, CbPricingError> {
    spec.validate()?;
    let mu_short = spec
        .lending
        .margin_tier
        .margin_ratio(spec.lending.enforce_post_july_2024_margin)?;
    let delist_spot = spec.delisting.effective_spot_threshold()?;
    let p_ref = spec.initial_conversion_price;
    let y0 = (spec.spot / p_ref).ln();
    let y_delist = if delist_spot > 0.0 {
        (delist_spot / p_ref).ln()
    } else {
        -2.5
    };
    let y_min = (-4.5_f64).min((y0.min(y_delist) - 2.0).floor());
    let y_max = (3.5_f64).max((y0 + 2.0).ceil());
    let n_x = spec.spot_grid_nodes;
    let dy = (y_max - y_min) / (n_x - 1) as f64;
    let spots: Vec<f64> = (0..n_x)
        .map(|i| p_ref * (y_min + i as f64 * dy).exp())
        .collect();

    let mut venues = Vec::with_capacity(2);
    if !spec.initial_venue.is_delisted() {
        venues.push(spec.initial_venue);
        if spec.delisting.st_transition_spot.is_some()
            && spec.delisting.st_daily_transition_prob > 0.0
            && !venues.contains(&ChinaVenueRegime::RiskWarningSt)
        {
            venues.push(ChinaVenueRegime::RiskWarningSt);
        }
    }

    let ratings = if spec.enable_all_ratings || spec.credit.has_off_diagonal_transitions() {
        CreditSuitabilityTier::ALL.to_vec()
    } else {
        vec![spec.initial_rating]
    };

    let dt_day = spec.maturity / spec.trading_days as f64;
    let (jump_lambda, raw_bins) =
        build_unclipped_jump_bins(spec.jump_model, spec.jump_quadrature_nodes);
    let venue_kernels: Vec<PreparedVenueKernel> = venues
        .iter()
        .map(|&v| prepare_venue_kernel(v, spec.base_volatility, dt_day, dy, jump_lambda, &raw_bins))
        .collect();

    let mut reset_prices = vec![spec.initial_conversion_price];
    if spec.lockup_ratchet.reset_propensity > 0.0
        && !spec.lockup_ratchet.reset_observation_times.is_empty()
    {
        let floor = spec
            .lockup_ratchet
            .soe_audited_bps
            .unwrap_or(0.0)
            .max(spec.lockup_ratchet.statutory_par_floor)
            .max(
                spec.lockup_ratchet
                    .max_dilution_ratio_multiplier
                    .map_or(0.0, |m| spec.initial_conversion_price / m),
            );
        if floor < spec.initial_conversion_price - 1e-9 {
            reset_prices.push(floor);
        }
    }

    // Build backward time mesh across trading days, splitting final Rannacher days into half-steps:
    let mut step_times = Vec::with_capacity(spec.trading_days + spec.rannacher_steps + 1);
    let mut step_thetas = Vec::with_capacity(spec.trading_days + spec.rannacher_steps);
    let mut step_is_day_close = Vec::with_capacity(spec.trading_days + spec.rannacher_steps);
    step_times.push(0.0);
    let r_days = spec.rannacher_steps.min(spec.trading_days);
    let cn_days = spec.trading_days - r_days;
    let max_explicit_diag = (spec.base_volatility * spec.base_volatility) / (dy * dy) + 1.0;

    for d in 1..=cn_days {
        let t = d as f64 * dt_day;
        let theta = (0.5_f64).max(1.0 - 0.90 / (dt_day * max_explicit_diag));
        step_times.push(t);
        step_thetas.push(theta);
        step_is_day_close.push(true);
    }
    for d in 0..r_days {
        let t_base = (cn_days + d) as f64 * dt_day;
        step_times.push(t_base + 0.5 * dt_day);
        step_thetas.push(1.0);
        step_is_day_close.push(false);
        step_times.push(t_base + dt_day);
        step_thetas.push(1.0);
        step_is_day_close.push(true);
    }
    let n_steps = step_thetas.len();
    let mut step_discrete_coupon = vec![0.0; n_steps + 1];
    for &(ct, amount) in &spec.coupon_schedule {
        let idx = step_times
            .iter()
            .enumerate()
            .min_by(|a, b| (a.1 - ct).abs().total_cmp(&(b.1 - ct).abs()))
            .map_or(n_steps, |(k, _)| k);
        step_discrete_coupon[idx] += amount;
    }
    let mut step_is_audit = vec![false; n_steps + 1];
    for &at in &spec.lockup_ratchet.mna_shortfall_audit_times {
        let idx = step_times
            .iter()
            .enumerate()
            .min_by(|a, b| (a.1 - at).abs().total_cmp(&(b.1 - at).abs()))
            .map_or(n_steps, |(k, _)| k);
        if idx > 0 {
            step_is_audit[idx] = true;
        }
    }
    let mut step_is_reset = vec![false; n_steps + 1];
    for &rt in &spec.lockup_ratchet.reset_observation_times {
        let idx = step_times
            .iter()
            .enumerate()
            .min_by(|a, b| (a.1 - rt).abs().total_cmp(&(b.1 - rt).abs()))
            .map_or(n_steps, |(k, _)| k);
        if idx > 0 && idx < n_steps {
            step_is_reset[idx] = true;
        }
    }

    Ok(PreparedProblem {
        n_x,
        y_min,
        dy,
        spots,
        venues,
        venue_kernels,
        ratings,
        d_max: spec.delisting.max_consecutive_days,
        reset_prices,
        delist_spot,
        mu_short,
        s_credit_ref: spec
            .credit_reference_spot
            .unwrap_or(spec.initial_conversion_price),
        step_times,
        step_thetas,
        step_is_day_close,
        step_discrete_coupon,
        step_is_audit,
        step_is_reset,
    })
}

fn rate_at(spec: &RegimeDelistingLendingPideSpec, t: f64) -> f64 {
    if spec.rate_curve_knots.is_empty() {
        spec.risk_free_rate
    } else {
        interp_piecewise_linear(&spec.rate_curve_knots, t)
    }
}

fn hazard_at_spot<T: Real>(
    credit: &CreditSuitabilitySpec,
    tier: CreditSuitabilityTier,
    spot: f64,
    s_ref: f64,
    credit_shift: T,
) -> T {
    let base = credit.tier_hazard_rates[tier.index()];
    let mult = if credit.spot_hazard_elasticity == 0.0 || base == 0.0 {
        1.0
    } else {
        (s_ref / spot.max(1e-8))
            .powf(credit.spot_hazard_elasticity)
            .clamp(0.05, credit.max_hazard_multiplier)
    };
    let raw = T::from_f64(base * mult) + credit_shift;
    if raw.val() < 0.0 { T::zero() } else { raw }
}

#[allow(clippy::too_many_arguments)]
fn obstacles_at(
    spec: &RegimeDelistingLendingPideSpec,
    t: f64,
    spot: f64,
    conv_price: f64,
    tier: CreditSuitabilityTier,
    straight_bond_only: bool,
) -> (f64, f64) {
    if straight_bond_only {
        return (f64::NEG_INFINITY, f64::INFINITY);
    }
    let conv_ratio = spec.par_value / conv_price;
    let conv_eligible = t >= spec.lockup_ratchet.lockup_end_time - 1e-12;
    let conv_val = if conv_eligible {
        conv_ratio * spot
    } else {
        f64::NEG_INFINITY
    };

    let mut put_val = f64::NEG_INFINITY;
    if let Some(put_px) = spec.conditional_put_price
        && t >= spec.conditional_put_start_time - 1e-12
        && spot < spec.conditional_put_trigger_ratio * conv_price
    {
        put_val = put_val.max(put_px);
    }
    if let Some(dg_put) = spec.credit.downgrade_put
        && tier >= dg_put.trigger_tier
        && t >= dg_put.start_time - 1e-12
        && t <= dg_put.end_time + 1e-12
    {
        put_val = put_val.max(dg_put.put_price);
    }

    let psi_lo = conv_val.max(put_val);
    let psi_hi = if let Some(call_px) = spec.soft_call_price
        && t >= spec.soft_call_start_time - 1e-12
        && !spec.lockup_ratchet.is_call_frozen(t)
        && spot >= spec.soft_call_trigger_ratio * conv_price
    {
        let holder_defense = if conv_eligible {
            call_px.max(conv_ratio * spot)
        } else {
            call_px
        };
        holder_defense.max(psi_lo)
    } else {
        f64::INFINITY
    };
    (psi_lo, psi_hi)
}

#[allow(clippy::too_many_arguments)]
fn apply_discrete_close_and_events<T: Real>(
    spec: &RegimeDelistingLendingPideSpec,
    prep: &PreparedProblem,
    step_idx: usize,
    straight_bond_only: bool,
    values: &mut [Vec<T>],
    scratch: &mut [Vec<T>],
) {
    let n_x = prep.n_x;
    // 1. Parisian delisting close update + optional ST board transition:
    if prep.step_is_day_close[step_idx - 1] {
        for s in 0..values.len() {
            scratch[s].copy_from_slice(&values[s]);
        }
        let st_v_idx = prep
            .venues
            .iter()
            .position(|&v| v == ChinaVenueRegime::RiskWarningSt);
        for r_idx in 0..prep.reset_prices.len() {
            let conv_ratio = if straight_bond_only {
                0.0
            } else {
                spec.par_value / prep.reset_prices[r_idx]
            };
            for (v_idx, &venue) in prep.venues.iter().enumerate() {
                for (g_idx, &tier) in prep.ratings.iter().enumerate() {
                    for c_par in 0..prep.d_max {
                        let dst = prep.slice_index(r_idx, v_idx, g_idx, c_par);
                        for i in 0..n_x {
                            let spot = prep.spots[i];
                            let next_c = if spot < prep.delist_spot {
                                c_par + 1
                            } else {
                                0
                            };
                            if next_c >= prep.d_max {
                                values[dst][i] = T::from_f64(spec.delisting.neeq_recovery_value(
                                    spec.par_value,
                                    conv_ratio,
                                    spot,
                                    tier,
                                ));
                            } else {
                                let stay_slice = prep.slice_index(r_idx, v_idx, g_idx, next_c);
                                let mut v_cont = scratch[stay_slice][i];
                                if let (Some(s_st), Some(st_idx)) =
                                    (spec.delisting.st_transition_spot, st_v_idx)
                                    && venue != ChinaVenueRegime::RiskWarningSt
                                    && spot < s_st
                                    && spec.delisting.st_daily_transition_prob > 0.0
                                {
                                    let p_st = spec.delisting.st_daily_transition_prob;
                                    let st_slice = prep.slice_index(r_idx, st_idx, g_idx, next_c);
                                    v_cont = scratch[stay_slice][i] * (1.0 - p_st)
                                        + scratch[st_slice][i] * p_st;
                                }
                                values[dst][i] = v_cont;
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. SZSE Art. 15–16 downward reset observation:
    let t = prep.step_times[step_idx];
    if !straight_bond_only
        && prep.step_is_reset[step_idx]
        && prep.reset_prices.len() == 2
        && !spec.lockup_ratchet.is_reset_frozen(t)
        && spec.lockup_ratchet.reset_propensity > 0.0
    {
        let p0 = prep.reset_prices[0];
        let p_floor = prep.reset_prices[1];
        let r0 = spec.par_value / p0;
        let r_floor = spec.par_value / p_floor;
        let prop = spec.lockup_ratchet.reset_propensity;
        for v_idx in 0..prep.venues.len() {
            for g_idx in 0..prep.ratings.len() {
                for c_par in 0..prep.d_max {
                    let s_unreset = prep.slice_index(0, v_idx, g_idx, c_par);
                    let s_floor = prep.slice_index(1, v_idx, g_idx, c_par);
                    for i in 0..n_x {
                        let spot = prep.spots[i];
                        if spot < spec.lockup_ratchet.reset_trigger_multiplier * p0 {
                            let p_new = spot.max(p_floor).min(p0);
                            let r_new = spec.par_value / p_new;
                            let w = ((r_new - r0) / (r_floor - r0)).clamp(0.0, 1.0);
                            let reset_val =
                                values[s_unreset][i] * (1.0 - w) + values[s_floor][i] * w;
                            if reset_val.val() > values[s_unreset][i].val() {
                                values[s_unreset][i] =
                                    values[s_unreset][i] * (1.0 - prop) + reset_val * prop;
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. SZSE Art. 41 M&A performance-shortfall mandatory 1.00-yuan repurchase-cancellation:
    if !straight_bond_only
        && prep.step_is_audit[step_idx]
        && spec.lockup_ratchet.mna_shortfall_probability > 0.0
        && spec.lockup_ratchet.mna_shortfall_cancel_fraction > 0.0
    {
        let p_sf = spec.lockup_ratchet.mna_shortfall_probability;
        let phi = spec.lockup_ratchet.mna_shortfall_cancel_fraction;
        let nominal_per_unit = 1.00 / (spec.lockup_ratchet.mna_lot_units as f64);
        let retain = 1.0 - p_sf * phi;
        let cash_add = p_sf * nominal_per_unit;
        for slice in values.iter_mut() {
            for v in slice.iter_mut() {
                *v = *v * retain + cash_add;
            }
        }
    }

    // 4. Discrete scheduled coupon cashflow:
    let disc_cpn = prep.step_discrete_coupon[step_idx];
    if disc_cpn > 0.0 {
        for slice in values.iter_mut() {
            for v in slice.iter_mut() {
                *v = *v + disc_cpn;
            }
        }
    }
}

struct PrimalRollbackOutput {
    values_t0: Vec<Vec<f64>>,
    step_policies: Vec<Vec<FrozenSlicePolicy>>,
    total_linear_solves: usize,
    total_nonlinear_iterations: usize,
    max_complementarity_residual: f64,
}

fn run_primal_rollback(
    spec: &RegimeDelistingLendingPideSpec,
    prep: &PreparedProblem,
    straight_bond_only: bool,
    record_policies: bool,
) -> Result<PrimalRollbackOutput, CbPricingError> {
    let n_slices = prep.slice_count();
    let n_x = prep.n_x;
    let n_steps = prep.step_thetas.len();
    let mut values = vec![vec![0.0; n_x]; n_slices];
    let mut next_values = vec![vec![0.0; n_x]; n_slices];
    let mut scratch = vec![vec![0.0; n_x]; n_slices];

    // Terminal condition at t = T:
    let conv_eligible_t = spec.maturity >= spec.lockup_ratchet.lockup_end_time - 1e-12;
    for (r_idx, &conv_px) in prep.reset_prices.iter().enumerate() {
        let conv_ratio = spec.par_value / conv_px;
        for v_idx in 0..prep.venues.len() {
            for g_idx in 0..prep.ratings.len() {
                for c_par in 0..prep.d_max {
                    let s_idx = prep.slice_index(r_idx, v_idx, g_idx, c_par);
                    for i in 0..n_x {
                        values[s_idx][i] = if straight_bond_only || !conv_eligible_t {
                            spec.redemption_value
                        } else {
                            spec.redemption_value.max(conv_ratio * prep.spots[i])
                        };
                    }
                }
            }
        }
    }

    let mut step_policies = if record_policies {
        vec![Vec::new(); n_steps]
    } else {
        Vec::new()
    };

    let mut total_linear_solves = 0_usize;
    let mut total_nonlinear_iterations = 0_usize;
    let mut max_comp_res = 0.0_f64;

    let mut jump_buf = vec![0.0; n_x];
    let mut rhs_fixed = vec![0.0; n_x];
    let mut psi_lo = vec![0.0; n_x];
    let mut psi_hi = vec![0.0; n_x];
    let mut beta_diag = vec![0.0; n_x];
    let mut u_iter = vec![0.0; n_x];
    let mut u_next = vec![0.0; n_x];
    let mut delta_pos = vec![false; n_x];
    let mut gamma_pos = vec![false; n_x];
    let mut delta_pos_prev = vec![false; n_x];
    let mut gamma_pos_prev = vec![false; n_x];
    let mut obs_action = vec![ObstacleAction::Hold; n_x];
    let mut lo = vec![0.0; n_x];
    let mut diag = vec![0.0; n_x];
    let mut hi = vec![0.0; n_x];
    let mut sys_rhs = vec![0.0; n_x];
    let mut base_lo = vec![0.0; n_x];
    let mut base_diag = vec![0.0; n_x];
    let mut base_hi = vec![0.0; n_x];
    let mut picard_diag = vec![0.0; n_x];
    let mut c_sc = vec![0.0; n_x];
    let mut d_sc = vec![0.0; n_x];

    for step in (0..n_steps).rev() {
        apply_discrete_close_and_events(
            spec,
            prep,
            step + 1,
            straight_bond_only,
            &mut values,
            &mut scratch,
        );

        let t_n = prep.step_times[step];
        let t_np1 = prep.step_times[step + 1];
        let dt = t_np1 - t_n;
        let inv_dt = 1.0 / dt;
        let theta = prep.step_thetas[step];
        let one_m_theta = 1.0 - theta;
        let r_n = rate_at(spec, t_n);
        let r_np1 = rate_at(spec, t_np1);
        let cont_coupon = spec.coupon_rate * spec.par_value;

        let mut policies_at_step = if record_policies {
            Vec::with_capacity(n_slices)
        } else {
            Vec::new()
        };

        for (r_idx, &conv_px) in prep.reset_prices.iter().enumerate() {
            let conv_ratio = if straight_bond_only {
                0.0
            } else {
                spec.par_value / conv_px
            };
            for (v_idx, &venue) in prep.venues.iter().enumerate() {
                let vk = &prep.venue_kernels[v_idx];
                let lend_n = if straight_bond_only {
                    LendingRegimeScalar {
                        lambda_eff: 0.0,
                        gap_factor: 0.0,
                    }
                } else {
                    compute_lending_scalar(
                        &spec.lending,
                        t_n,
                        venue,
                        prep.mu_short,
                        0.0,
                        spec.lending.recall_hazard,
                    )
                };
                let lend_np1 = if straight_bond_only {
                    LendingRegimeScalar {
                        lambda_eff: 0.0,
                        gap_factor: 0.0,
                    }
                } else {
                    compute_lending_scalar(
                        &spec.lending,
                        t_np1,
                        venue,
                        prep.mu_short,
                        0.0,
                        spec.lending.recall_hazard,
                    )
                };

                for (g_idx, &tier) in prep.ratings.iter().enumerate() {
                    let tg = tier.index();
                    let suit_spread = spec.credit.tier_suitability_spreads[tg];
                    let rating_diag_out = if prep.ratings.len() > 1 {
                        -spec.credit.rating_generator[tg][tg]
                    } else {
                        0.0
                    };

                    for c_par in 0..prep.d_max {
                        let s_idx = prep.slice_index(r_idx, v_idx, g_idx, c_par);
                        let v_prev = &values[s_idx];

                        if vk.jump_lambda > 0.0 {
                            eval_jump_integral(
                                v_prev,
                                &prep.spots,
                                &vk.jump_stencils,
                                conv_ratio,
                                &mut jump_buf,
                            );
                        } else {
                            jump_buf.fill(0.0);
                        }

                        if straight_bond_only {
                            delta_pos_prev.fill(false);
                            gamma_pos_prev.fill(false);
                        } else {
                            extract_derivative_signs(
                                v_prev,
                                prep.dy,
                                &mut delta_pos_prev,
                                &mut gamma_pos_prev,
                            );
                        }

                        for i in 0..n_x {
                            let spot = prep.spots[i];
                            let (lo_obs, hi_obs) =
                                obstacles_at(spec, t_n, spot, conv_px, tier, straight_bond_only);
                            psi_lo[i] = lo_obs;
                            psi_hi[i] = hi_obs;

                            let lam_np1 =
                                hazard_at_spot(&spec.credit, tier, spot, prep.s_credit_ref, 0.0);
                            let lam_n = lam_np1;
                            let rec_val = spec.par_value * spec.credit.bond_recovery_rate;
                            let source =
                                (theta * lam_n + one_m_theta * lam_np1) * rec_val + cont_coupon;

                            let mut rating_coupling = 0.0;
                            if prep.ratings.len() > 1 {
                                for (other_g_idx, &other_tier) in prep.ratings.iter().enumerate() {
                                    if other_g_idx != g_idx {
                                        let q_rate =
                                            spec.credit.rating_generator[tg][other_tier.index()];
                                        if q_rate > 0.0 {
                                            let other_s =
                                                prep.slice_index(r_idx, v_idx, other_g_idx, c_par);
                                            rating_coupling += q_rate * values[other_s][i];
                                        }
                                    }
                                }
                            }

                            let exp_op = if one_m_theta > 0.0 {
                                let (w_lo, w_diag, w_hi) = spatial_row_coeffs(
                                    i,
                                    n_x,
                                    prep.dy,
                                    vk.sigma_m,
                                    r_np1,
                                    spec.dividend_yield,
                                    lam_np1,
                                    spec.credit.equity_default_loss,
                                    suit_spread,
                                    vk.jump_lambda,
                                    vk.jump_compensator,
                                    rating_diag_out,
                                    lend_np1,
                                    delta_pos_prev[i],
                                    gamma_pos_prev[i],
                                );
                                let left = if i > 0 { w_lo * v_prev[i - 1] } else { 0.0 };
                                let right = if i + 1 < n_x {
                                    w_hi * v_prev[i + 1]
                                } else {
                                    0.0
                                };
                                left + w_diag * v_prev[i] + right
                            } else {
                                0.0
                            };

                            rhs_fixed[i] = inv_dt * v_prev[i]
                                + one_m_theta * exp_op
                                + vk.jump_lambda * jump_buf[i]
                                + rating_coupling
                                + source;

                            let (b_w_lo, b_w_diag, b_w_hi) = spatial_row_coeffs(
                                i,
                                n_x,
                                prep.dy,
                                vk.sigma_m,
                                r_n,
                                spec.dividend_yield,
                                lam_n,
                                spec.credit.equity_default_loss,
                                suit_spread,
                                vk.jump_lambda,
                                vk.jump_compensator,
                                rating_diag_out,
                                LendingRegimeScalar {
                                    lambda_eff: 0.0,
                                    gap_factor: 0.0,
                                },
                                false,
                                false,
                            );
                            base_lo[i] = -theta * b_w_lo;
                            base_diag[i] = inv_dt - theta * b_w_diag;
                            base_hi[i] = -theta * b_w_hi;
                            beta_diag[i] = base_diag[i] + theta * lend_n.lambda_eff / prep.dy;
                            picard_diag[i] = base_diag[i] + beta_diag[i];
                            u_iter[i] = v_prev[i].clamp(psi_lo[i], psi_hi[i]);
                        }

                        if straight_bond_only {
                            solve_tridiagonal(
                                &base_lo,
                                &base_diag,
                                &base_hi,
                                &rhs_fixed,
                                &mut c_sc,
                                &mut d_sc,
                                &mut u_iter,
                            );
                            total_linear_solves += 1;
                            total_nonlinear_iterations += 1;
                            next_values[s_idx].copy_from_slice(&u_iter);
                            continue;
                        }

                        let mut converged = false;
                        let mut final_comp_res = 0.0_f64;

                        for iter in 0..spec.max_nonlinear_iterations {
                            extract_derivative_signs(
                                &u_iter,
                                prep.dy,
                                &mut delta_pos,
                                &mut gamma_pos,
                            );

                            // Evaluate M(pi(u_iter)) * u_iter - rhs_fixed and complementarity residual:
                            let mut comp_res = 0.0_f64;
                            for i in 0..n_x {
                                let lam_n = hazard_at_spot(
                                    &spec.credit,
                                    tier,
                                    prep.spots[i],
                                    prep.s_credit_ref,
                                    0.0,
                                );
                                let (w_lo, w_diag, w_hi) = spatial_row_coeffs(
                                    i,
                                    n_x,
                                    prep.dy,
                                    vk.sigma_m,
                                    r_n,
                                    spec.dividend_yield,
                                    lam_n,
                                    spec.credit.equity_default_loss,
                                    suit_spread,
                                    vk.jump_lambda,
                                    vk.jump_compensator,
                                    rating_diag_out,
                                    lend_n,
                                    delta_pos[i],
                                    gamma_pos[i],
                                );
                                let m_lo = -theta * w_lo;
                                let m_diag = inv_dt - theta * w_diag;
                                let m_hi = -theta * w_hi;
                                lo[i] = m_lo;
                                diag[i] = m_diag;
                                hi[i] = m_hi;

                                let mu_val = (if i > 0 { m_lo * u_iter[i - 1] } else { 0.0 })
                                    + m_diag * u_iter[i]
                                    + (if i + 1 < n_x {
                                        m_hi * u_iter[i + 1]
                                    } else {
                                        0.0
                                    });
                                let r_i = mu_val - rhs_fixed[i];

                                let w_pdas = u_iter[i] - r_i / beta_diag[i];
                                let z_clamped = w_pdas.clamp(psi_lo[i], psi_hi[i]);
                                let phi_i = (u_iter[i] - z_clamped).abs();
                                comp_res = comp_res.max(phi_i);

                                obs_action[i] = if w_pdas <= psi_lo[i] {
                                    ObstacleAction::Lower
                                } else if w_pdas >= psi_hi[i] {
                                    ObstacleAction::Upper
                                } else {
                                    ObstacleAction::Hold
                                };
                                sys_rhs[i] = z_clamped;
                            }

                            final_comp_res = comp_res;
                            if iter > 0 && comp_res <= spec.policy_tolerance {
                                converged = true;
                                break;
                            }

                            total_nonlinear_iterations += 1;
                            match spec.solver_mode {
                                NonlinearHjbSolverMode::HowardPolicyIteration => {
                                    if iter <= 14 {
                                        for i in 0..n_x {
                                            match obs_action[i] {
                                                ObstacleAction::Hold => {
                                                    sys_rhs[i] = rhs_fixed[i];
                                                }
                                                ObstacleAction::Lower => {
                                                    lo[i] = 0.0;
                                                    diag[i] = 1.0;
                                                    hi[i] = 0.0;
                                                    sys_rhs[i] = psi_lo[i];
                                                }
                                                ObstacleAction::Upper => {
                                                    lo[i] = 0.0;
                                                    diag[i] = 1.0;
                                                    hi[i] = 0.0;
                                                    sys_rhs[i] = psi_hi[i];
                                                }
                                            }
                                        }
                                        solve_tridiagonal(
                                            &lo,
                                            &diag,
                                            &hi,
                                            &sys_rhs,
                                            &mut c_sc,
                                            &mut d_sc,
                                            &mut u_next,
                                        );
                                    } else {
                                        // Degenerate tie-flip fallback: proximal contraction step
                                        for i in 0..n_x {
                                            let base_u = (if i > 0 {
                                                base_lo[i] * u_iter[i - 1]
                                            } else {
                                                0.0
                                            }) + base_diag[i] * u_iter[i]
                                                + (if i + 1 < n_x {
                                                    base_hi[i] * u_iter[i + 1]
                                                } else {
                                                    0.0
                                                });
                                            sys_rhs[i] = base_u + beta_diag[i] * sys_rhs[i];
                                        }
                                        solve_tridiagonal(
                                            &base_lo,
                                            &picard_diag,
                                            &base_hi,
                                            &sys_rhs,
                                            &mut c_sc,
                                            &mut d_sc,
                                            &mut u_next,
                                        );
                                    }
                                    total_linear_solves += 1;
                                }
                                NonlinearHjbSolverMode::PicardFixedPoint => {
                                    for i in 0..n_x {
                                        let base_u = (if i > 0 {
                                            base_lo[i] * u_iter[i - 1]
                                        } else {
                                            0.0
                                        }) + base_diag[i] * u_iter[i]
                                            + (if i + 1 < n_x {
                                                base_hi[i] * u_iter[i + 1]
                                            } else {
                                                0.0
                                            });
                                        sys_rhs[i] = base_u + beta_diag[i] * sys_rhs[i];
                                    }
                                    solve_tridiagonal(
                                        &base_lo,
                                        &picard_diag,
                                        &base_hi,
                                        &sys_rhs,
                                        &mut c_sc,
                                        &mut d_sc,
                                        &mut u_next,
                                    );
                                    total_linear_solves += 1;
                                }
                            }
                            u_iter.copy_from_slice(&u_next);
                        }

                        if !converged && final_comp_res > 1e-6 {
                            return Err(solver_err(format!(
                                "nonlinear HJB solver did not converge at step {step}: residual {final_comp_res:.3e}"
                            )));
                        }
                        if u_iter.iter().any(|v| !v.is_finite()) {
                            return Err(CbPricingError::NonFiniteResult);
                        }
                        max_comp_res = max_comp_res.max(final_comp_res);
                        next_values[s_idx].copy_from_slice(&u_iter);

                        if record_policies {
                            extract_derivative_signs(
                                &u_iter,
                                prep.dy,
                                &mut delta_pos,
                                &mut gamma_pos,
                            );
                            policies_at_step.push(FrozenSlicePolicy {
                                obstacle: obs_action.clone(),
                                delta_pos: delta_pos.clone(),
                                gamma_pos: gamma_pos.clone(),
                                delta_pos_prev: delta_pos_prev.clone(),
                                gamma_pos_prev: gamma_pos_prev.clone(),
                            });
                        }
                    }
                }
            }
        }

        if record_policies {
            step_policies[step] = policies_at_step;
        }
        std::mem::swap(&mut values, &mut next_values);
    }

    Ok(PrimalRollbackOutput {
        values_t0: values,
        step_policies,
        total_linear_solves,
        total_nonlinear_iterations,
        max_complementarity_residual: max_comp_res,
    })
}

type ActiveTangentJet = Dual<4>;

fn run_active_policy_tangent_rollback(
    spec: &RegimeDelistingLendingPideSpec,
    prep: &PreparedProblem,
    step_policies: &[Vec<FrozenSlicePolicy>],
) -> Vec<Vec<ActiveTangentJet>> {
    let n_slices = prep.slice_count();
    let n_x = prep.n_x;
    let n_steps = prep.step_thetas.len();
    let mut values = vec![vec![ActiveTangentJet::zero(); n_x]; n_slices];
    let mut next_values = vec![vec![ActiveTangentJet::zero(); n_x]; n_slices];
    let mut scratch = vec![vec![ActiveTangentJet::zero(); n_x]; n_slices];

    let q_borrow_shift = ActiveTangentJet {
        val: 0.0,
        d: [1.0, 0.0, 0.0, 0.0],
    };
    let recall_hazard = ActiveTangentJet {
        val: spec.lending.recall_hazard,
        d: [0.0, 1.0, 0.0, 0.0],
    };
    let credit_shift = ActiveTangentJet {
        val: 0.0,
        d: [0.0, 0.0, 1.0, 0.0],
    };
    let rate_shift = ActiveTangentJet {
        val: 0.0,
        d: [0.0, 0.0, 0.0, 1.0],
    };

    let conv_eligible_t = spec.maturity >= spec.lockup_ratchet.lockup_end_time - 1e-12;
    for (r_idx, &conv_px) in prep.reset_prices.iter().enumerate() {
        let conv_ratio = spec.par_value / conv_px;
        for v_idx in 0..prep.venues.len() {
            for g_idx in 0..prep.ratings.len() {
                for c_par in 0..prep.d_max {
                    let s_idx = prep.slice_index(r_idx, v_idx, g_idx, c_par);
                    for i in 0..n_x {
                        let pay = if conv_eligible_t {
                            spec.redemption_value.max(conv_ratio * prep.spots[i])
                        } else {
                            spec.redemption_value
                        };
                        values[s_idx][i] = ActiveTangentJet::from_f64(pay);
                    }
                }
            }
        }
    }

    let mut jump_buf = vec![ActiveTangentJet::zero(); n_x];
    let mut lo = vec![ActiveTangentJet::zero(); n_x];
    let mut diag = vec![ActiveTangentJet::zero(); n_x];
    let mut hi = vec![ActiveTangentJet::zero(); n_x];
    let mut rhs = vec![ActiveTangentJet::zero(); n_x];
    let mut c_sc = vec![ActiveTangentJet::zero(); n_x];
    let mut d_sc = vec![ActiveTangentJet::zero(); n_x];

    for step in (0..n_steps).rev() {
        apply_discrete_close_and_events(spec, prep, step + 1, false, &mut values, &mut scratch);

        let t_n = prep.step_times[step];
        let t_np1 = prep.step_times[step + 1];
        let dt = t_np1 - t_n;
        let inv_dt = 1.0 / dt;
        let theta = prep.step_thetas[step];
        let one_m_theta = 1.0 - theta;
        let r_n = ActiveTangentJet::from_f64(rate_at(spec, t_n)) + rate_shift;
        let r_np1 = ActiveTangentJet::from_f64(rate_at(spec, t_np1)) + rate_shift;
        let cont_coupon = spec.coupon_rate * spec.par_value;

        for (r_idx, &conv_px) in prep.reset_prices.iter().enumerate() {
            let conv_ratio = spec.par_value / conv_px;
            for (v_idx, &venue) in prep.venues.iter().enumerate() {
                let vk = &prep.venue_kernels[v_idx];
                let lend_n = compute_lending_scalar(
                    &spec.lending,
                    t_n,
                    venue,
                    prep.mu_short,
                    q_borrow_shift,
                    recall_hazard,
                );
                let lend_np1 = compute_lending_scalar(
                    &spec.lending,
                    t_np1,
                    venue,
                    prep.mu_short,
                    q_borrow_shift,
                    recall_hazard,
                );

                for (g_idx, &tier) in prep.ratings.iter().enumerate() {
                    let tg = tier.index();
                    let suit_spread = spec.credit.tier_suitability_spreads[tg];
                    let rating_diag_out = if prep.ratings.len() > 1 {
                        -spec.credit.rating_generator[tg][tg]
                    } else {
                        0.0
                    };

                    for c_par in 0..prep.d_max {
                        let s_idx = prep.slice_index(r_idx, v_idx, g_idx, c_par);
                        let pol = &step_policies[step][s_idx];
                        let v_prev = &values[s_idx];

                        if vk.jump_lambda > 0.0 {
                            eval_jump_integral(
                                v_prev,
                                &prep.spots,
                                &vk.jump_stencils,
                                conv_ratio,
                                &mut jump_buf,
                            );
                        } else {
                            jump_buf.fill(ActiveTangentJet::zero());
                        }

                        for i in 0..n_x {
                            let spot = prep.spots[i];
                            let (psi_lo_i, psi_hi_i) =
                                obstacles_at(spec, t_n, spot, conv_px, tier, false);
                            match pol.obstacle[i] {
                                ObstacleAction::Lower => {
                                    lo[i] = ActiveTangentJet::zero();
                                    diag[i] = ActiveTangentJet::one();
                                    hi[i] = ActiveTangentJet::zero();
                                    rhs[i] = ActiveTangentJet::from_f64(psi_lo_i);
                                }
                                ObstacleAction::Upper => {
                                    lo[i] = ActiveTangentJet::zero();
                                    diag[i] = ActiveTangentJet::one();
                                    hi[i] = ActiveTangentJet::zero();
                                    rhs[i] = ActiveTangentJet::from_f64(psi_hi_i);
                                }
                                ObstacleAction::Hold => {
                                    let lam_n = hazard_at_spot(
                                        &spec.credit,
                                        tier,
                                        spot,
                                        prep.s_credit_ref,
                                        credit_shift,
                                    );
                                    let lam_np1 = lam_n;
                                    let rec_val = spec.par_value * spec.credit.bond_recovery_rate;
                                    let source = (lam_n * theta + lam_np1 * one_m_theta) * rec_val
                                        + cont_coupon;

                                    let mut rating_coupling = ActiveTangentJet::zero();
                                    if prep.ratings.len() > 1 {
                                        for (other_g_idx, &other_tier) in
                                            prep.ratings.iter().enumerate()
                                        {
                                            if other_g_idx != g_idx {
                                                let q_rate = spec.credit.rating_generator[tg]
                                                    [other_tier.index()];
                                                if q_rate > 0.0 {
                                                    let other_s = prep.slice_index(
                                                        r_idx,
                                                        v_idx,
                                                        other_g_idx,
                                                        c_par,
                                                    );
                                                    rating_coupling += values[other_s][i] * q_rate;
                                                }
                                            }
                                        }
                                    }

                                    let exp_op = if one_m_theta > 0.0 {
                                        let (w_lo, w_diag, w_hi) = spatial_row_coeffs(
                                            i,
                                            n_x,
                                            prep.dy,
                                            vk.sigma_m,
                                            r_np1,
                                            spec.dividend_yield,
                                            lam_np1,
                                            spec.credit.equity_default_loss,
                                            suit_spread,
                                            vk.jump_lambda,
                                            vk.jump_compensator,
                                            rating_diag_out,
                                            lend_np1,
                                            pol.delta_pos_prev[i],
                                            pol.gamma_pos_prev[i],
                                        );
                                        let left = if i > 0 {
                                            w_lo * v_prev[i - 1]
                                        } else {
                                            ActiveTangentJet::zero()
                                        };
                                        let right = if i + 1 < n_x {
                                            w_hi * v_prev[i + 1]
                                        } else {
                                            ActiveTangentJet::zero()
                                        };
                                        left + w_diag * v_prev[i] + right
                                    } else {
                                        ActiveTangentJet::zero()
                                    };

                                    let (m_w_lo, m_w_diag, m_w_hi) = spatial_row_coeffs(
                                        i,
                                        n_x,
                                        prep.dy,
                                        vk.sigma_m,
                                        r_n,
                                        spec.dividend_yield,
                                        lam_n,
                                        spec.credit.equity_default_loss,
                                        suit_spread,
                                        vk.jump_lambda,
                                        vk.jump_compensator,
                                        rating_diag_out,
                                        lend_n,
                                        pol.delta_pos[i],
                                        pol.gamma_pos[i],
                                    );
                                    lo[i] = m_w_lo * (-theta);
                                    diag[i] = ActiveTangentJet::from_f64(inv_dt) - m_w_diag * theta;
                                    hi[i] = m_w_hi * (-theta);
                                    rhs[i] = v_prev[i] * inv_dt
                                        + exp_op * one_m_theta
                                        + jump_buf[i] * vk.jump_lambda
                                        + rating_coupling
                                        + source;
                                }
                            }
                        }

                        solve_tridiagonal(
                            &lo,
                            &diag,
                            &hi,
                            &rhs,
                            &mut c_sc,
                            &mut d_sc,
                            &mut next_values[s_idx],
                        );
                    }
                }
            }
        }
        std::mem::swap(&mut values, &mut next_values);
    }

    values
}

/// Solve the coupled multi-venue, rating-suitability, Parisian delisting-cascade, and
/// post-July-2024 securities-lending nonlinear HJB-PIDE.
pub fn solve_regime_delisting_lending_pide(
    spec: &RegimeDelistingLendingPideSpec,
) -> Result<RegimeDelistingLendingReport, CbPricingError> {
    let prep = prepare_problem(spec)?;
    let par_fen = (spec.par_value * 100.0).round() as i128;
    let conv_px_fen = (spec.initial_conversion_price * 100.0).round() as i128;
    let exact_initial_settlement =
        ExactConversionSettlement::from_par_and_price_fen(par_fen, conv_px_fen)?;

    let conv_ratio_0 = spec.par_value / spec.initial_conversion_price;
    let parity_value = conv_ratio_0 * spec.spot;
    let neeq_delisted_value = spec.delisting.neeq_recovery_value(
        spec.par_value,
        conv_ratio_0,
        spec.spot,
        spec.initial_rating,
    );
    let neeq_straight_bond_floor =
        spec.delisting
            .neeq_recovery_value(spec.par_value, 0.0, spec.spot, spec.initial_rating);

    if spec.initial_venue.is_delisted() {
        return Ok(RegimeDelistingLendingReport {
            value: neeq_delisted_value,
            greeks: RegimeDelistingLendingGreeks {
                delta: spec.delisting.neeq_equity_beta * conv_ratio_0,
                gamma: 0.0,
                borrow_fee_dv01: 0.0,
                recall_hazard_sensitivity: 0.0,
                credit_spread_cs01: 0.0,
            },
            parisian_clock_values: vec![neeq_delisted_value; prep.d_max + 1],
            neeq_delisted_value,
            straight_bond_floor: neeq_straight_bond_floor,
            parity_value,
            effective_venue_volatility: 0.0,
            clipped_jump_compensator: 0.0,
            exact_initial_settlement,
            total_linear_solves: 0,
            total_nonlinear_iterations: 0,
            max_complementarity_residual: 0.0,
        });
    }

    let primal = run_primal_rollback(spec, &prep, false, spec.compute_greeks)?;
    let straight_out = run_primal_rollback(spec, &prep, true, false)?;

    let v0_idx = prep
        .venues
        .iter()
        .position(|&v| v == spec.initial_venue)
        .unwrap_or(0);
    let g0_idx = prep
        .ratings
        .iter()
        .position(|&g| g == spec.initial_rating)
        .unwrap_or(0);
    let y0 = (spec.spot / spec.initial_conversion_price).ln();

    let mut parisian_clock_values = Vec::with_capacity(prep.d_max + 1);
    let mut spline_d1_at_c0 = 0.0;
    let mut spline_d2_at_c0 = 0.0;

    let (lo_t0, hi_t0) = obstacles_at(
        spec,
        0.0,
        spec.spot,
        spec.initial_conversion_price,
        spec.initial_rating,
        false,
    );

    for c_par in 0..prep.d_max {
        let s_idx = prep.slice_index(0, v0_idx, g0_idx, c_par);
        let (v_c, d1_c, d2_c) =
            eval_natural_cubic_spline(prep.y_min, prep.dy, &primal.values_t0[s_idx], y0);
        parisian_clock_values.push(v_c.clamp(lo_t0, hi_t0));
        if c_par == spec.initial_parisian_days {
            spline_d1_at_c0 = d1_c;
            spline_d2_at_c0 = d2_c;
        }
    }
    parisian_clock_values.push(neeq_delisted_value);

    let value = parisian_clock_values[spec.initial_parisian_days];
    let straight_bond_floor = if spec.initial_parisian_days == prep.d_max {
        neeq_straight_bond_floor
    } else {
        let s_idx = prep.slice_index(0, v0_idx, g0_idx, spec.initial_parisian_days);
        let (bf, _, _) =
            eval_natural_cubic_spline(prep.y_min, prep.dy, &straight_out.values_t0[s_idx], y0);
        bf
    };

    let greeks = if spec.initial_parisian_days == prep.d_max {
        RegimeDelistingLendingGreeks {
            delta: spec.delisting.neeq_equity_beta * conv_ratio_0,
            gamma: 0.0,
            borrow_fee_dv01: 0.0,
            recall_hazard_sensitivity: 0.0,
            credit_spread_cs01: 0.0,
        }
    } else if spec.compute_greeks {
        let tangent_t0 = run_active_policy_tangent_rollback(spec, &prep, &primal.step_policies);
        let s_idx = prep.slice_index(0, v0_idx, g0_idx, spec.initial_parisian_days);
        let (val_jet, _, _) =
            eval_natural_cubic_spline(prep.y_min, prep.dy, &tangent_t0[s_idx], y0);
        RegimeDelistingLendingGreeks {
            delta: spline_d1_at_c0 / spec.spot,
            gamma: (spline_d2_at_c0 - spline_d1_at_c0) / (spec.spot * spec.spot),
            borrow_fee_dv01: val_jet.d[0] * 1e-4,
            recall_hazard_sensitivity: val_jet.d[1],
            credit_spread_cs01: val_jet.d[2] * 1e-4,
        }
    } else {
        RegimeDelistingLendingGreeks::default()
    };

    let vk0 = &prep.venue_kernels[v0_idx];
    Ok(RegimeDelistingLendingReport {
        value,
        greeks,
        parisian_clock_values,
        neeq_delisted_value,
        straight_bond_floor,
        parity_value,
        effective_venue_volatility: vk0.sigma_m,
        clipped_jump_compensator: vk0.jump_compensator,
        exact_initial_settlement,
        total_linear_solves: primal.total_linear_solves,
        total_nonlinear_iterations: primal.total_nonlinear_iterations,
        max_complementarity_residual: primal.max_complementarity_residual,
    })
}
