use crate::errors::CbContractError;
use ql_ad::ScaledJetCoeff as Wide;
use ql_time::Date;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct InstrumentId(String);

impl InstrumentId {
    pub fn new(value: impl Into<String>) -> Result<Self, CbContractError> {
        let value = value.into();
        let valid = !value.is_empty()
            && value.len() <= 64
            && value
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'));
        if valid {
            Ok(Self(value))
        } else {
            Err(CbContractError::InvalidInstrumentId)
        }
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Venue {
    Sse,
    Szse,
    Cibm,
}

impl Venue {
    pub fn code(&self) -> &'static str {
        match self {
            Self::Sse => "SSE",
            Self::Szse => "SZSE",
            Self::Cibm => "CIBM",
        }
    }
}

/// Endogenous equity dilution upon conversion (Hull 2022 Ch. 10.11/15.10;
/// Thorp & Kassouf 1967 Appendix; Koziol 2004 Ch. 4;
/// SZSE Guideline No. 15 Art. 12 treasury-share offset).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum DilutionMode {
    #[default]
    Undiluted,
    /// Simultaneous block conversion of all bonds.
    BlockDilution,
    /// Competitive conversion approximation internalizing half the net new shares.
    CompetitiveStrategic,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DilutionTerms {
    pub existing_shares: f64,
    pub total_issue_units: f64,
    #[serde(default)]
    pub treasury_shares: f64,
    #[serde(default)]
    pub mode: DilutionMode,
}

impl DilutionTerms {
    pub fn validate(&self) -> Result<(), crate::errors::CbPricingError> {
        if !self.existing_shares.is_finite()
            || self.existing_shares <= 0.0
            || !self.total_issue_units.is_finite()
            || self.total_issue_units < 0.0
            || !self.treasury_shares.is_finite()
            || self.treasury_shares < 0.0
        {
            return Err(crate::errors::CbPricingError::InvalidRequest(
                "dilution requires positive existing shares and non-negative issue units and treasury shares, all finite".into(),
            ));
        }
        Ok(())
    }

    /// Share of the post-conversion equity retained by existing shareholders.
    pub fn effective_ratio_multiplier(&self, conversion_ratio: f64) -> f64 {
        self.retained(conversion_ratio, 1.)
    }

    fn participation(&self, ratio: f64) -> f64 {
        if ratio <= 0. || self.total_issue_units <= 0. {
            return 0.;
        }
        match self.mode {
            DilutionMode::Undiluted => 0.,
            DilutionMode::BlockDilution => 1.,
            DilutionMode::CompetitiveStrategic => 0.5,
        }
    }

    // Keep the active side at exact exhaustion of treasury shares.
    fn issuance(&self, ratio: f64, fraction: f64) -> Option<Wide> {
        let net = Wide::from_f64(self.total_issue_units) * ratio
            - Wide::from_f64(self.treasury_shares.max(0.));
        (fraction > 0. && net.hi >= 0.).then(|| net * fraction)
    }

    pub(crate) fn new_to_existing(&self, ratio: f64) -> f64 {
        self.issuance(ratio, self.participation(ratio))
            .map_or(0., |new| (new / self.existing_shares).to_f64())
    }

    pub(crate) fn retained(&self, ratio: f64, amount: f64) -> f64 {
        let fraction = self.participation(ratio);
        if fraction == 0. {
            return amount;
        }
        let net = self
            .total_issue_units
            .mul_add(ratio, -self.treasury_shares.max(0.));
        if net < 0. {
            return amount;
        }
        let issued = net * fraction;
        let multiplier = self.existing_shares / (self.existing_shares + issued);
        if issued.is_normal() && multiplier.is_normal() {
            return amount * multiplier;
        }
        // The gross shares or the retention factor may not fit in f64.
        let old = Wide::from_f64(self.existing_shares);
        self.issuance(ratio, fraction)
            .map_or(amount, |new| (old * amount / (old + new)).to_f64())
    }
}

/// Variable-ratio mandatory conversion payoff schedule (Nelken 1999 Ch. 3;
/// De Spiegeleer & Schoutens 2011 Ch. 2.3).
/// Configuring this schedule replaces voluntary exercise. An earlier
/// contractual mandatory date brings the forced election forward.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum MandatoryConversionTerms {
    /// PERCS (Preferred Equity Redemption Cumulative Stock): capped equity
    /// participation `R_base * min(S, cap_price)`.
    Percs { cap_price: f64 },
    /// DECS / ACES / PRIDES: three-zone variable conversion ratio with lower
    /// conversion price `lower_conversion_price` (`X_L`) and upper conversion
    /// price `upper_conversion_price` (`X_U >= X_L`).
    Decs {
        lower_conversion_price: f64,
        upper_conversion_price: f64,
    },
}

impl MandatoryConversionTerms {
    pub fn validate(&self) -> Result<(), crate::errors::CbPricingError> {
        match self {
            Self::Percs { cap_price } if cap_price.is_finite() && *cap_price > 0.0 => Ok(()),
            Self::Percs { .. } => Err(crate::errors::CbPricingError::InvalidRequest(
                "PERCS cap_price must be finite and positive".into(),
            )),
            Self::Decs {
                lower_conversion_price,
                upper_conversion_price,
            } if lower_conversion_price.is_finite()
                && *lower_conversion_price > 0.0
                && upper_conversion_price.is_finite()
                && *upper_conversion_price >= *lower_conversion_price =>
            {
                Ok(())
            }
            Self::Decs { .. } => Err(crate::errors::CbPricingError::InvalidRequest(
                "DECS conversion prices must be finite, positive, and ordered".into(),
            )),
        }
    }

    pub fn effective_conversion_ratio(&self, principal: f64, base_ratio: f64, spot: f64) -> f64 {
        let (num, den, _) = self.share_fraction(principal, base_ratio, spot);
        (num / den).to_f64()
    }

    // Share count n/d. The last flag distinguishes a floating denominator
    // d=S (fixed value) from a fixed share count, including at the strikes.
    fn share_fraction(&self, principal: f64, base_ratio: f64, spot: f64) -> (Wide, f64, bool) {
        let live = spot.is_finite() && spot > 0.;
        match *self {
            Self::Percs { cap_price } => {
                let base = Wide::from_f64(base_ratio.max(0.));
                if live && spot >= cap_price {
                    (base * cap_price, spot, true)
                } else {
                    (base, 1., false)
                }
            }
            Self::Decs {
                lower_conversion_price: low,
                upper_conversion_price: high,
            } => {
                let amount = Wide::from_f64(principal.max(0.));
                if !live || spot <= low {
                    (amount, low, false)
                } else if spot >= high {
                    (amount, high, false)
                } else {
                    (amount, spot, true)
                }
            }
        }
    }

    /// Settlement on the remaining principal. DECS uses the contractual
    /// strikes on the wings and the observed share price between them.
    pub fn mandatory_payoff(
        &self,
        principal: f64,
        base_ratio: f64,
        spot: f64,
        dilution: Option<&DilutionTerms>,
    ) -> f64 {
        mandatory_settlement(principal, base_ratio, spot.max(0.), Some(self), dilution).0
    }
}

// Value and spot delta of a forced conversion. Keeping n and d separate
// handles share counts outside f64 and avoids cancellation of the fixed
// payment's delta. The derivative at treasury exhaustion uses issuance.
pub(crate) fn mandatory_settlement(
    principal: f64,
    base_ratio: f64,
    spot: f64,
    terms: Option<&MandatoryConversionTerms>,
    dilution: Option<&DilutionTerms>,
) -> (f64, Wide) {
    let (n, d, fixed_value) = terms.map_or_else(
        || (Wide::from_f64(base_ratio), 1., false),
        |t| t.share_fraction(principal, base_ratio, spot),
    );
    if let Some(t) = dilution {
        let f = t.participation(n.hi);
        let gross = n * t.total_issue_units;
        // In the capped region the gross count has three factors.
        // Subtract treasury holdings before rounding the small net issue.
        let shift = gross.exp2;
        let net = ql_ad::sum_products(&[
            (n.scale_exp2(-shift), [t.total_issue_units]),
            (
                -Wide::from_f64(t.treasury_shares.max(0.)).scale_exp2(-shift),
                [d],
            ),
        ]);
        if f > 0. && net >= 0. {
            let issued = Wide::from_f64(net).scale_exp2(shift);
            let total = Wide::from_f64(t.existing_shares) * d + issued * f;
            let shares = n * t.existing_shares / total;
            let delta = if fixed_value {
                shares * (gross * f / total)
            } else {
                shares
            };
            return ((shares * spot).to_f64(), delta);
        }
    }
    if fixed_value {
        (n.to_f64(), Wide::ZERO)
    } else {
        let shares = n / d;
        ((shares * spot).to_f64(), shares)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Currency {
    Cny,
    Hkd,
    Usd,
    Other(String),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum InstrumentClass {
    PublicOffering,
    PrivatePlacement,
    Restructuring,
    Exchangeable,
    SecuredOrGuaranteed,
    MandatoryConversion,
    Other(String),
}

impl InstrumentClass {
    pub fn ordinary_public(&self) -> bool {
        matches!(self, Self::PublicOffering)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CreditSupport {
    pub guarantor: Option<String>,
    pub secured: bool,
    pub recovery_rate: f64,
}

impl Default for CreditSupport {
    fn default() -> Self {
        Self {
            guarantor: None,
            secured: false,
            recovery_rate: 0.4,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransferRestrictions {
    pub restricted: bool,
    pub conversion_lockup_until: Option<Date>,
}

/// Point-in-time reason a holder may or may not convert.
///
/// Keeping the reason explicit prevents a global transfer restriction from
/// being silently treated as an ordinary open conversion window.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConversionEligibility {
    Available,
    OutsideWindow,
    RestrictedTransfer,
    Suspended,
    Lockup,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConversionSettlementTerms {
    pub settlement_lag_days: u32,
    pub minimum_units: f64,
    pub fractional_cash_in_lieu: bool,
    pub accrued_interest_on_conversion: bool,
    pub price_decimals: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversionSuspension {
    pub start_date: Date,
    pub end_date: Date,
}

impl Default for ConversionSettlementTerms {
    fn default() -> Self {
        Self {
            settlement_lag_days: 0,
            minimum_units: 1.0,
            fractional_cash_in_lieu: true,
            accrued_interest_on_conversion: false,
            price_decimals: 4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DefaultResolutionPolicy {
    BondRecovery,
    EquityAndBondRecovery,
    CashSettlement,
    StockSettlement,
}

impl DefaultResolutionPolicy {
    /// Total and bond-floor payoff of a continuous credit jump. Scheduled
    /// default settlements instead pay their resolved contractual cash.
    pub(crate) fn continuous_payoffs<T: ql_ad::Real>(self, cash: T, equity: T) -> (T, T) {
        if self == Self::StockSettlement {
            (equity, T::zero())
        } else {
            (cash.max_val(equity), cash)
        }
    }

    /// Policies currently implemented by the deterministic TF/AFV event
    /// adapter. Other settlement forms remain explicit typed capabilities.
    pub fn deterministic_supported(&self) -> bool {
        matches!(self, Self::BondRecovery | Self::CashSettlement)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DefaultTerms {
    pub policy: DefaultResolutionPolicy,
    pub recovery_rate: f64,
    pub equity_loss: f64,
    pub accrued_coupon: bool,
    pub default_date: Option<Date>,
}

impl Default for DefaultTerms {
    fn default() -> Self {
        Self {
            policy: DefaultResolutionPolicy::BondRecovery,
            recovery_rate: 0.4,
            equity_loss: 1.0,
            accrued_coupon: false,
            default_date: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DayCountConvention {
    Act365Fixed,
    Act360,
    ActActIcma,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CouponKind {
    Fixed { rate: f64 },
    Floating { index: String, spread: f64 },
}

impl CouponKind {
    pub fn is_floating(&self) -> bool {
        matches!(self, Self::Floating { .. })
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CouponPeriod {
    pub start_date: Date,
    pub end_date: Date,
    pub payment_date: Date,
    pub kind: CouponKind,
    pub day_count: DayCountConvention,
    pub ex_coupon_days: u32,
    /// Floating reset/fixing date. `None` means the accrual start date.
    pub fixing_date: Option<Date>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExchangeableDividendRule {
    #[default]
    ProportionalSpot,
    AdditiveConversionPrice,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConversionTerms {
    pub window_start: Date,
    pub window_end: Date,
    pub initial_ratio: f64,
    pub initial_price: f64,
    pub minimum_units: f64,
    pub fractional_cash_in_lieu: bool,
    pub settlement_lag_days: u32,
    pub accrued_interest: bool,
    pub mandatory_conversion_date: Option<Date>,
    pub suspension_windows: Vec<ConversionSuspension>,
    #[serde(default)]
    pub exchangeable_dividend_rule: ExchangeableDividendRule,
}

impl ConversionTerms {
    pub fn is_suspended(&self, date: Date) -> bool {
        self.suspension_windows
            .iter()
            .any(|window| date >= window.start_date && date <= window.end_date)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IssuerCallWindow {
    pub start_date: Date,
    pub end_date: Date,
    pub price: f64,
    pub notice_days: u32,
    pub hard_protection_until: Option<Date>,
    pub trigger: Option<TriggerRule>,
    pub clean_price: bool,
    #[serde(default)]
    pub call_waivers: Vec<CallWaiverWindow>,
}

impl IssuerCallWindow {
    /// A waiver discards all prior closes, including when it spans only a weekend.
    pub(crate) fn observation_start(&self, as_of: Date) -> Date {
        self.call_waivers
            .iter()
            .filter(|w| w.start_date <= as_of)
            .map(|w| w.end_date)
            .chain(self.hard_protection_until)
            .max()
            .map_or(self.start_date, |end| self.start_date.max(end.add_days(1)))
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HolderPutWindow {
    pub start_date: Date,
    pub end_date: Date,
    pub price: f64,
    pub notice_days: u32,
    pub clean_price: bool,
    #[serde(default)]
    pub trigger: Option<TriggerRule>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CallWaiverWindow {
    pub start_date: Date,
    pub end_date: Date,
    #[serde(default)]
    pub source_id: String,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum TriggerDirection {
    #[default]
    AtLeast,
    Greater,
    AtMost,
    Less,
}

impl TriggerDirection {
    pub(crate) const fn code(&self) -> u8 {
        match self {
            Self::AtLeast => 0,
            Self::Greater => 1,
            Self::AtMost => 2,
            Self::Less => 3,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TriggerRule {
    pub threshold: f64,
    pub required_days: usize,
    pub window_days: usize,
    pub missing_policy: MissingObservationPolicy,
    #[serde(default)]
    pub direction: TriggerDirection,
}

impl Default for TriggerRule {
    fn default() -> Self {
        Self {
            threshold: 1.0,
            required_days: 1,
            window_days: 1,
            missing_policy: MissingObservationPolicy::CountAsNonQualifying,
            direction: TriggerDirection::default(),
        }
    }
}

impl TriggerRule {
    pub(crate) fn valid(&self) -> bool {
        self.threshold.is_finite()
            && self.threshold > 0.0
            && self.required_days > 0
            && self.required_days <= self.window_days
    }

    pub fn qualifies(&self, close: f64, conversion_price: f64) -> bool {
        if !close.is_finite() || !conversion_price.is_finite() || conversion_price <= 0.0 {
            return false;
        }
        let threshold = conversion_price * self.threshold;
        if !threshold.is_finite() {
            return false;
        }
        match self.direction {
            TriggerDirection::AtLeast => close >= threshold,
            TriggerDirection::Greater => close > threshold,
            TriggerDirection::AtMost => close <= threshold,
            TriggerDirection::Less => close < threshold,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StatutoryResetFloor {
    #[serde(default)]
    pub audited_bps: Option<f64>,
    #[serde(default)]
    pub par_floor: Option<f64>,
    #[serde(default)]
    pub avg_20d_spot: Option<f64>,
    #[serde(default)]
    pub prev_1d_spot: Option<f64>,
}

impl StatutoryResetFloor {
    pub fn effective_floor(&self) -> f64 {
        [
            self.audited_bps,
            self.par_floor,
            self.avg_20d_spot,
            self.prev_1d_spot,
        ]
        .into_iter()
        .flatten()
        .filter(|value| value.is_finite())
        .fold(0.0, f64::max)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResetRule {
    pub effective_date: Date,
    pub lower_bound: f64,
    pub upper_bound: Option<f64>,
    pub reset_price: f64,
    pub trigger: Option<TriggerRule>,
    pub floor_ratio: Option<f64>,
    #[serde(default)]
    pub statutory_floor: Option<StatutoryResetFloor>,
    pub source_id: String,
}

impl ResetRule {
    pub fn effective_floor(&self) -> f64 {
        self.statutory_floor
            .as_ref()
            .map_or(0.0, StatutoryResetFloor::effective_floor)
    }

    pub fn adjusted_conversion_price(&self, candidate: f64) -> f64 {
        self.adjusted_conversion_price_with_reference(candidate, candidate)
    }

    /// Apply the reset bounds and an optional legal floor ratio relative to a
    /// reference conversion price (normally the current resolved price).
    pub fn adjusted_conversion_price_with_reference(
        &self,
        candidate: f64,
        reference_price: f64,
    ) -> f64 {
        let legal_floor = self
            .floor_ratio
            .filter(|ratio| ratio.is_finite() && *ratio > 0.0)
            .map_or(0.0, |ratio| ratio * reference_price);
        let lower = self.lower_bound.max(0.0);
        let upper = self.upper_bound.unwrap_or(f64::INFINITY).max(lower);
        let statutory_floor = self.effective_floor();
        let lower = lower.max(legal_floor).max(statutory_floor);
        candidate
            .max(lower)
            .min(upper)
            .min(self.reset_price.max(lower))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum InterpolationPolicy {
    Linear,
    Previous,
    RejectBetweenKnots,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExtrapolationPolicy {
    Clamp,
    Reject,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MakeWholeKnot {
    pub remaining_years: f64,
    pub additional_ratio: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MakeWholeRule {
    pub effective_date: Date,
    pub knots: Vec<MakeWholeKnot>,
    pub interpolation: InterpolationPolicy,
    pub extrapolation: ExtrapolationPolicy,
    pub ratio_cap: Option<f64>,
    pub source_id: String,
}

impl MakeWholeRule {
    fn valid_knots(&self) -> bool {
        !self.knots.is_empty()
            && self.knots.iter().all(|knot| {
                knot.remaining_years.is_finite()
                    && knot.remaining_years >= 0.0
                    && knot.additional_ratio.is_finite()
                    && knot.additional_ratio >= 0.0
            })
            && self
                .knots
                .windows(2)
                .all(|pair| pair[0].remaining_years < pair[1].remaining_years)
    }

    pub fn additional_ratio(&self, remaining_years: f64) -> Result<f64, CbContractError> {
        if !remaining_years.is_finite()
            || !self.valid_knots()
            || self
                .ratio_cap
                .is_some_and(|cap| !cap.is_finite() || cap < 0.0)
        {
            return Err(CbContractError::InvalidMakeWholeTable);
        }
        let capped = |value: f64| self.ratio_cap.map_or(value, |cap| value.min(cap));
        let upper_index = self
            .knots
            .partition_point(|knot| knot.remaining_years < remaining_years);
        // A quoted knot always wins over another knot within the time tolerance.
        if let Some(knot) = self.knots.get(upper_index)
            && knot.remaining_years == remaining_years
        {
            return Ok(capped(knot.additional_ratio));
        }
        if let Some(knot) = self
            .knots
            .iter()
            .find(|knot| (knot.remaining_years - remaining_years).abs() <= 1e-12)
        {
            return Ok(capped(knot.additional_ratio));
        }
        let (Some(first), Some(last)) = (self.knots.first(), self.knots.last()) else {
            return Err(CbContractError::InvalidMakeWholeTable);
        };
        if remaining_years < first.remaining_years {
            return match self.extrapolation {
                ExtrapolationPolicy::Clamp => Ok(capped(first.additional_ratio)),
                ExtrapolationPolicy::Reject => Err(CbContractError::UnsupportedClause(
                    "make-whole query below table domain".into(),
                )),
            };
        }
        if remaining_years > last.remaining_years {
            return match self.extrapolation {
                ExtrapolationPolicy::Clamp => Ok(capped(last.additional_ratio)),
                ExtrapolationPolicy::Reject => Err(CbContractError::UnsupportedClause(
                    "make-whole query above table domain".into(),
                )),
            };
        }
        let upper = &self.knots[upper_index];
        let lower = &self.knots[upper_index - 1];
        match self.interpolation {
            InterpolationPolicy::Linear => {
                let weight = (remaining_years - lower.remaining_years)
                    / (upper.remaining_years - lower.remaining_years);
                Ok(capped(
                    lower.additional_ratio
                        + weight * (upper.additional_ratio - lower.additional_ratio),
                ))
            }
            InterpolationPolicy::Previous => Ok(capped(lower.additional_ratio)),
            InterpolationPolicy::RejectBetweenKnots => Err(CbContractError::UnsupportedClause(
                "make-whole interpolation between knots is disabled".into(),
            )),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CorporateAction {
    PartialRedemption {
        effective_date: Date,
        fraction: f64,
        source_id: String,
    },
    Dividend {
        ex_date: Date,
        #[serde(alias = "cash_amount")]
        amount_per_share: f64,
        source_id: String,
    },
    EquityDistribution {
        ex_date: Date,
        cash_dividend_per_share: f64,
        bonus_share_rate: f64,
        new_share_rate: f64,
        new_share_price: f64,
        source_id: String,
    },
    RightsIssue {
        effective_date: Date,
        subscription_price: f64,
        rights_ratio: f64,
        source_id: String,
    },
    AdditionalIssue {
        effective_date: Date,
        issue_price: f64,
        additional_ratio: f64,
        source_id: String,
    },
    BonusOrSplit {
        effective_date: Date,
        factor: f64,
        source_id: String,
    },
    CapitalReduction {
        effective_date: Date,
        factor: f64,
        source_id: String,
    },
    DownwardReset {
        effective_date: Date,
        new_price: f64,
        source_id: String,
    },
}

impl CorporateAction {
    pub fn date(&self) -> Date {
        match self {
            Self::PartialRedemption { effective_date, .. }
            | Self::RightsIssue { effective_date, .. }
            | Self::AdditionalIssue { effective_date, .. }
            | Self::BonusOrSplit { effective_date, .. }
            | Self::CapitalReduction { effective_date, .. }
            | Self::DownwardReset { effective_date, .. } => *effective_date,
            Self::Dividend { ex_date, .. } => *ex_date,
            Self::EquityDistribution { ex_date, .. } => *ex_date,
        }
    }

    /// Stable legal ordering rank for same-date state replay and event
    /// lowering. Cash distributions precede equity-ratio adjustments.
    pub fn canonical_rank(&self) -> u8 {
        match self {
            Self::Dividend { .. } | Self::EquityDistribution { .. } => 10,
            Self::RightsIssue { .. } | Self::AdditionalIssue { .. } => 20,
            Self::BonusOrSplit { .. } | Self::CapitalReduction { .. } => 30,
            Self::DownwardReset { .. } => 40,
            Self::PartialRedemption { .. } => 50,
        }
    }

    /// Source identity used as the deterministic tie-breaker for same-date
    /// distinct actions.
    pub fn source_id(&self) -> &str {
        match self {
            Self::PartialRedemption { source_id, .. }
            | Self::Dividend { source_id, .. }
            | Self::EquityDistribution { source_id, .. }
            | Self::RightsIssue { source_id, .. }
            | Self::AdditionalIssue { source_id, .. }
            | Self::BonusOrSplit { source_id, .. }
            | Self::CapitalReduction { source_id, .. }
            | Self::DownwardReset { source_id, .. } => source_id,
        }
    }

    pub(crate) fn validate(&self) -> Result<(), CbContractError> {
        if self.source_id().trim().is_empty() {
            return Err(CbContractError::InvalidCorporateAction);
        }
        match self {
            CorporateAction::PartialRedemption { fraction, .. }
                if !fraction.is_finite() || *fraction <= 0.0 || *fraction > 1.0 =>
            {
                return Err(CbContractError::InvalidCorporateAction);
            }
            CorporateAction::BonusOrSplit { factor, .. }
            | CorporateAction::CapitalReduction { factor, .. }
                if !factor.is_finite() || *factor <= 0.0 =>
            {
                return Err(CbContractError::InvalidCorporateAction);
            }
            CorporateAction::Dividend {
                amount_per_share, ..
            } if !amount_per_share.is_finite() || *amount_per_share < 0.0 => {
                return Err(CbContractError::InvalidCorporateAction);
            }
            CorporateAction::EquityDistribution {
                cash_dividend_per_share,
                bonus_share_rate,
                new_share_rate,
                new_share_price,
                ..
            } if !cash_dividend_per_share.is_finite()
                || *cash_dividend_per_share < 0.0
                || !bonus_share_rate.is_finite()
                || *bonus_share_rate < 0.0
                || !new_share_rate.is_finite()
                || *new_share_rate < 0.0
                || !new_share_price.is_finite()
                || *new_share_price <= 0.0 =>
            {
                return Err(CbContractError::InvalidCorporateAction);
            }
            CorporateAction::RightsIssue {
                subscription_price,
                rights_ratio,
                ..
            } if !subscription_price.is_finite()
                || *subscription_price <= 0.0
                || !rights_ratio.is_finite()
                || *rights_ratio < 0.0 =>
            {
                return Err(CbContractError::InvalidCorporateAction);
            }
            CorporateAction::AdditionalIssue {
                issue_price,
                additional_ratio,
                ..
            } if !issue_price.is_finite()
                || *issue_price <= 0.0
                || !additional_ratio.is_finite()
                || *additional_ratio < 0.0 =>
            {
                return Err(CbContractError::InvalidCorporateAction);
            }
            CorporateAction::DownwardReset { new_price, .. }
                if !new_price.is_finite() || *new_price <= 0.0 =>
            {
                return Err(CbContractError::InvalidCorporateAction);
            }
            _ => {}
        }
        Ok(())
    }

    /// Whether two same-date actions cannot be applied independently.
    pub fn conflicts_on_same_date(&self, other: &Self) -> bool {
        if self.date() != other.date() {
            return false;
        }
        if self.source_id() == other.source_id() {
            return true;
        }
        // Distinct cash actions of the same class are independently ordered.
        // Actions with different canonical ranks already have an explicit
        // legal order (for example a dividend followed by a split).  Actions
        // sharing a rank must be the same permitted class; this keeps
        // Dividend + EquityDistribution symmetric and conflicting.
        if matches!(
            (self, other),
            (Self::Dividend { .. }, Self::Dividend { .. })
                | (
                    Self::PartialRedemption { .. },
                    Self::PartialRedemption { .. }
                )
        ) {
            return false;
        }
        self.canonical_rank() == other.canonical_rank()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MissingObservationPolicy {
    Skip,
    CountAsNonQualifying,
    Fail,
}

impl MissingObservationPolicy {
    pub(crate) const fn code(&self) -> u8 {
        match self {
            Self::Skip => 0,
            Self::CountAsNonQualifying => 1,
            Self::Fail => 2,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Timestamp(pub String);

impl Timestamp {
    pub fn validate(&self) -> Result<(), CbContractError> {
        let bytes = self.0.as_bytes();
        let number = |range: std::ops::Range<usize>| -> Option<u16> {
            let digits = bytes.get(range)?;
            if !digits.iter().all(u8::is_ascii_digit) {
                return None;
            }
            Some(
                digits
                    .iter()
                    .fold(0_u16, |value, digit| value * 10 + u16::from(*digit - b'0')),
            )
        };
        let valid_prefix = bytes.len() >= 20
            && bytes[4] == b'-'
            && bytes[7] == b'-'
            && bytes[10] == b'T'
            && bytes[13] == b':'
            && bytes[16] == b':'
            && number(0..4).is_some()
            && number(5..7).is_some()
            && number(8..10).is_some()
            && number(11..13).is_some()
            && number(14..16).is_some()
            && number(17..19).is_some();
        let date_valid = valid_prefix
            && number(0..4)
                .zip(number(5..7))
                .zip(number(8..10))
                .is_some_and(|((year, month), day)| {
                    Date::from_ymd(year as i32, month as u8, day as u8).is_ok()
                });
        let clock_valid = valid_prefix
            && number(11..13).is_some_and(|hour| hour < 24)
            && number(14..16).is_some_and(|minute| minute < 60)
            && number(17..19).is_some_and(|second| second < 60);
        let timezone_start = if self.0.ends_with('Z') {
            Some(bytes.len() - 1)
        } else if bytes.len() >= 6
            && matches!(bytes[bytes.len() - 6], b'+' | b'-')
            && bytes[bytes.len() - 3] == b':'
        {
            Some(bytes.len() - 6)
        } else {
            None
        };
        let fractional_valid = timezone_start.is_some_and(|start| {
            start == 19
                || (start > 20
                    && start - 20 <= 9
                    && bytes[19] == b'.'
                    && bytes[20..start].iter().all(u8::is_ascii_digit))
        });
        let timezone_valid = timezone_start.is_some_and(|start| {
            if self.0.ends_with('Z') {
                start == bytes.len() - 1
            } else {
                number(start + 1..start + 3)
                    .zip(number(start + 4..start + 6))
                    .is_some_and(|(hour, minute)| {
                        (bytes[start] == b'+' || bytes[start] == b'-') && hour <= 23 && minute <= 59
                    })
            }
        });
        if date_valid && clock_valid && fractional_valid && timezone_valid {
            Ok(())
        } else {
            Err(CbContractError::UnsupportedClause(
                "timestamp must be a valid explicit timezone-bearing value".into(),
            ))
        }
    }

    /// Parse this timestamp and return a signed UTC nanosecond coordinate.
    ///
    /// The date component is deliberately based on the engine's `Date::days`
    /// coordinate, so ordering is exact and does not depend on lexical
    /// timezone spellings (`+08:00` versus `Z`).
    pub fn to_utc_nanos(&self) -> Result<i128, CbContractError> {
        self.validate()?;
        let bytes = self.0.as_bytes();
        let number = |start: usize, end: usize| -> i128 {
            bytes[start..end].iter().fold(0_i128, |value, digit| {
                value * 10 + i128::from(*digit - b'0')
            })
        };
        let year = number(0, 4) as i32;
        let month = number(5, 7) as u8;
        let day = number(8, 10) as u8;
        let hour = number(11, 13);
        let minute = number(14, 16);
        let second = number(17, 19);
        let timezone_start = if self.0.ends_with('Z') {
            bytes.len() - 1
        } else {
            bytes.len() - 6
        };
        let fractional_nanos = if timezone_start == 19 {
            0_i128
        } else {
            let digits = timezone_start - 20;
            let raw = number(20, timezone_start);
            raw * 10_i128.pow((9 - digits) as u32)
        };
        let offset_seconds = if self.0.ends_with('Z') {
            0_i128
        } else {
            let sign = if bytes[timezone_start] == b'-' {
                -1_i128
            } else {
                1_i128
            };
            sign * (number(timezone_start + 1, timezone_start + 3) * 3_600
                + number(timezone_start + 4, timezone_start + 6) * 60)
        };
        let date = Date::from_ymd(year, month, day).map_err(|_| {
            CbContractError::UnsupportedClause("timestamp contains an invalid date".into())
        })?;
        let local_nanos = date.days() as i128 * 86_400_000_000_000_i128
            + hour * 3_600_000_000_000_i128
            + minute * 60_000_000_000_i128
            + second * 1_000_000_000_i128
            + fractional_nanos;
        Ok(local_nanos - offset_seconds * 1_000_000_000_i128)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CbSchemaVersion {
    pub major: u16,
    pub minor: u16,
}

impl Default for CbSchemaVersion {
    fn default() -> Self {
        Self { major: 1, minor: 0 }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConvertibleBondSpec {
    pub schema_version: CbSchemaVersion,
    pub id: InstrumentId,
    pub venue: Venue,
    pub currency: Currency,
    pub instrument_class: InstrumentClass,
    pub credit_support: CreditSupport,
    pub transfer_restrictions: TransferRestrictions,
    pub conversion_settlement: ConversionSettlementTerms,
    pub face_per_unit: f64,
    pub issue_date: Date,
    /// First date from which coupon accrual is measured.  This can precede
    /// the public offering date represented by `issue_date` when a prospectus
    /// defines an earlier accrued-interest period.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accrual_start_date: Option<Date>,
    pub listing_date: Date,
    pub maturity_date: Date,
    pub coupons: Vec<CouponPeriod>,
    pub conversion: ConversionTerms,
    pub issuer_calls: Vec<IssuerCallWindow>,
    pub holder_puts: Vec<HolderPutWindow>,
    pub resets: Vec<ResetRule>,
    pub make_whole: Option<MakeWholeRule>,
    pub corporate_actions: Vec<CorporateAction>,
    pub default_terms: DefaultTerms,
    #[serde(default = "default_redemption_100")]
    pub maturity_redemption_pct: f64,
    #[serde(default)]
    pub final_coupon_included_in_redemption: bool,
}

/// Inputs for the statutory six-year public-offering Chinese convertible-bond
/// template used on SSE and SZSE.  Coupon rates are decimal annual rates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChineseStandard6YParams {
    pub id: String,
    pub venue: Venue,
    pub issue_date: Date,
    pub listing_date: Date,
    pub initial_conversion_price: f64,
    pub step_up_rates: [f64; 6],
    pub maturity_redemption_pct: f64,
    pub final_coupon_included_in_redemption: bool,
    pub soft_call_threshold: f64,
    pub soft_call_notice_days: u32,
    pub conditional_put_threshold: f64,
    pub conditional_put_price: f64,
    pub downward_reset_threshold: f64,
    pub downward_reset_floor: f64,
}

fn default_redemption_100() -> f64 {
    100.0
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ValidatedContractSpec {
    pub schema_version: CbSchemaVersion,
    pub spec: ConvertibleBondSpec,
}

/// Descriptive alias retained for callers that use the full instrument name.
pub type ValidatedConvertibleBondSpec = ValidatedContractSpec;

impl ConvertibleBondSpec {
    /// Build and validate the ordinary six-year Chinese public-offering
    /// template, including annual step-up coupons and the standard 15/30 and
    /// 30/30 contingent clauses.
    pub fn chinese_standard_6y(params: ChineseStandard6YParams) -> Result<Self, CbContractError> {
        if !matches!(params.venue, Venue::Sse | Venue::Szse) {
            return Err(CbContractError::UnsupportedClause(
                "six-year public-offering template requires SSE or SZSE".into(),
            ));
        }
        if !params.initial_conversion_price.is_finite() || params.initial_conversion_price <= 0.0 {
            return Err(CbContractError::InvalidNumber {
                field: "initial_conversion_price".into(),
                rule: "finite and positive".into(),
            });
        }
        if params
            .step_up_rates
            .iter()
            .any(|rate| !rate.is_finite() || *rate < 0.0)
        {
            return Err(CbContractError::InvalidNumber {
                field: "step_up_rates".into(),
                rule: "finite and non-negative".into(),
            });
        }
        if !params.maturity_redemption_pct.is_finite() || params.maturity_redemption_pct <= 0.0 {
            return Err(CbContractError::InvalidNumber {
                field: "maturity_redemption_pct".into(),
                rule: "finite and positive".into(),
            });
        }
        if !params.soft_call_threshold.is_finite()
            || params.soft_call_threshold <= 0.0
            || !params.conditional_put_threshold.is_finite()
            || params.conditional_put_threshold <= 0.0
            || !params.downward_reset_threshold.is_finite()
            || params.downward_reset_threshold <= 0.0
            || !params.conditional_put_price.is_finite()
            || params.conditional_put_price <= 0.0
            || !params.downward_reset_floor.is_finite()
            || params.downward_reset_floor <= 0.0
        {
            return Err(CbContractError::InvalidNumber {
                field: "conditional clause parameters".into(),
                rule: "finite and positive".into(),
            });
        }

        let maturity_date = params.issue_date.add_months(72, false);
        let window_start = params.issue_date.add_months(6, false);
        let mut coupons = Vec::with_capacity(6);
        for year in 1_usize..=6 {
            let start_date = params.issue_date.add_months(12 * (year as i32 - 1), false);
            let end_date = params.issue_date.add_months(12 * year as i32, false);
            coupons.push(CouponPeriod {
                start_date,
                end_date,
                payment_date: end_date,
                kind: CouponKind::Fixed {
                    rate: params.step_up_rates[year - 1],
                },
                day_count: DayCountConvention::ActActIcma,
                ex_coupon_days: 0,
                fixing_date: None,
            });
        }
        let spec = Self {
            schema_version: CbSchemaVersion::default(),
            id: InstrumentId::new(params.id)?,
            venue: params.venue,
            currency: Currency::Cny,
            instrument_class: InstrumentClass::PublicOffering,
            credit_support: CreditSupport::default(),
            transfer_restrictions: TransferRestrictions::default(),
            conversion_settlement: ConversionSettlementTerms::default(),
            face_per_unit: 100.0,
            issue_date: params.issue_date,
            accrual_start_date: None,
            listing_date: params.listing_date,
            maturity_date,
            coupons,
            conversion: ConversionTerms {
                window_start,
                window_end: maturity_date,
                initial_ratio: 100.0 / params.initial_conversion_price,
                initial_price: params.initial_conversion_price,
                minimum_units: 1.0,
                fractional_cash_in_lieu: true,
                settlement_lag_days: 0,
                accrued_interest: false,
                mandatory_conversion_date: None,
                suspension_windows: Vec::new(),
                exchangeable_dividend_rule: ExchangeableDividendRule::default(),
            },
            issuer_calls: vec![IssuerCallWindow {
                start_date: window_start,
                end_date: maturity_date,
                price: 100.0,
                notice_days: params.soft_call_notice_days,
                hard_protection_until: None,
                trigger: Some(TriggerRule {
                    threshold: params.soft_call_threshold,
                    required_days: 15,
                    window_days: 30,
                    missing_policy: MissingObservationPolicy::Skip,
                    direction: TriggerDirection::AtLeast,
                }),
                clean_price: true,
                call_waivers: Vec::new(),
            }],
            holder_puts: vec![HolderPutWindow {
                start_date: params.issue_date.add_months(48, false),
                end_date: maturity_date,
                price: params.conditional_put_price,
                notice_days: 0,
                clean_price: true,
                trigger: Some(TriggerRule {
                    threshold: params.conditional_put_threshold,
                    required_days: 30,
                    window_days: 30,
                    missing_policy: MissingObservationPolicy::Skip,
                    direction: TriggerDirection::Less,
                }),
            }],
            resets: vec![ResetRule {
                effective_date: window_start,
                lower_bound: params.downward_reset_floor,
                upper_bound: None,
                reset_price: params.downward_reset_floor,
                trigger: Some(TriggerRule {
                    threshold: params.downward_reset_threshold,
                    required_days: 15,
                    window_days: 30,
                    missing_policy: MissingObservationPolicy::Skip,
                    direction: TriggerDirection::Less,
                }),
                floor_ratio: None,
                statutory_floor: Some(StatutoryResetFloor {
                    audited_bps: None,
                    par_floor: Some(params.downward_reset_floor),
                    avg_20d_spot: None,
                    prev_1d_spot: None,
                }),
                source_id: "chinese-standard-6y-reset".into(),
            }],
            make_whole: None,
            corporate_actions: Vec::new(),
            default_terms: DefaultTerms::default(),
            maturity_redemption_pct: params.maturity_redemption_pct,
            final_coupon_included_in_redemption: params.final_coupon_included_in_redemption,
        };
        spec.clone().validate()?;
        Ok(spec)
    }

    pub fn validate(self) -> Result<ValidatedContractSpec, CbContractError> {
        if self.schema_version.major != 1 {
            return Err(CbContractError::UnsupportedSchema(format!(
                "{}.{}",
                self.schema_version.major, self.schema_version.minor
            )));
        }
        if self.face_per_unit <= 0.0 || !self.face_per_unit.is_finite() {
            return Err(CbContractError::InvalidNumber {
                field: "face_per_unit".into(),
                rule: "positive".into(),
            });
        }
        if self.issue_date > self.listing_date || self.listing_date > self.maturity_date {
            return Err(CbContractError::InvalidChronology {
                field: "issue/listing/maturity".into(),
            });
        }
        if self
            .accrual_start_date
            .is_some_and(|date| date > self.maturity_date)
        {
            return Err(CbContractError::InvalidChronology {
                field: "accrual start date".into(),
            });
        }
        if self.conversion.window_start < self.issue_date
            || self.conversion.window_end > self.maturity_date
            || self.conversion.window_start > self.conversion.window_end
        {
            return Err(CbContractError::InvalidChronology {
                field: "conversion window".into(),
            });
        }
        if self.conversion.suspension_windows.iter().any(|window| {
            window.start_date < self.issue_date
                || window.start_date > window.end_date
                || window.end_date > self.maturity_date
        }) {
            return Err(CbContractError::InvalidChronology {
                field: "conversion suspension window".into(),
            });
        }
        if self
            .transfer_restrictions
            .conversion_lockup_until
            .is_some_and(|date| date < self.issue_date || date > self.maturity_date)
        {
            return Err(CbContractError::InvalidChronology {
                field: "conversion lock-up".into(),
            });
        }
        if self
            .conversion
            .mandatory_conversion_date
            .is_some_and(|date| date < self.issue_date || date > self.maturity_date)
        {
            return Err(CbContractError::InvalidChronology {
                field: "mandatory conversion date".into(),
            });
        }
        for (field, value, rule) in [
            (
                "conversion.initial_ratio",
                self.conversion.initial_ratio,
                "positive",
            ),
            (
                "conversion.initial_price",
                self.conversion.initial_price,
                "positive",
            ),
            (
                "conversion.minimum_units",
                self.conversion.minimum_units,
                "positive",
            ),
            (
                "conversion_settlement.minimum_units",
                self.conversion_settlement.minimum_units,
                "positive",
            ),
            (
                "credit_support.recovery_rate",
                self.credit_support.recovery_rate,
                "between zero and one",
            ),
            (
                "default_terms.recovery_rate",
                self.default_terms.recovery_rate,
                "between zero and one",
            ),
            (
                "default_terms.equity_loss",
                self.default_terms.equity_loss,
                "between zero and one",
            ),
        ] {
            if !value.is_finite()
                || (rule == "positive" && value <= 0.0)
                || (rule == "between zero and one" && !(0.0..=1.0).contains(&value))
            {
                return Err(CbContractError::InvalidNumber {
                    field: field.into(),
                    rule: rule.into(),
                });
            }
        }
        let accrual_start_date = self.accrual_start_date.unwrap_or(self.issue_date);
        let mut previous_end = accrual_start_date;
        for coupon in &self.coupons {
            if coupon.start_date < accrual_start_date
                || coupon.end_date > self.maturity_date
                || coupon.start_date >= coupon.end_date
                || coupon.payment_date < coupon.end_date
                || coupon.payment_date > self.maturity_date
                || coupon.start_date < previous_end
            {
                return Err(CbContractError::InvalidCouponSchedule);
            }
            if coupon
                .fixing_date
                .is_some_and(|date| date < accrual_start_date || date > coupon.end_date)
            {
                return Err(CbContractError::InvalidChronology {
                    field: "floating coupon fixing date".into(),
                });
            }
            match &coupon.kind {
                CouponKind::Fixed { rate } | CouponKind::Floating { spread: rate, .. }
                    if !rate.is_finite() =>
                {
                    return Err(CbContractError::InvalidNumber {
                        field: "coupon rate/spread".into(),
                        rule: "finite".into(),
                    });
                }
                _ => {}
            }
            previous_end = coupon.end_date;
        }
        for call in &self.issuer_calls {
            if call.start_date > call.end_date
                || call.start_date < self.issue_date
                || call.end_date > self.maturity_date
                || !call.price.is_finite()
                || call.price <= 0.0
            {
                return Err(CbContractError::InvalidChronology {
                    field: "issuer call window".into(),
                });
            }
            if call
                .hard_protection_until
                .is_some_and(|date| date < self.issue_date || date > self.maturity_date)
            {
                return Err(CbContractError::InvalidChronology {
                    field: "issuer call hard protection".into(),
                });
            }
            if let Some(trigger) = &call.trigger {
                validate_trigger_rule(trigger)?;
            }
            if call.call_waivers.iter().any(|waiver| {
                waiver.start_date < self.issue_date
                    || waiver.start_date > waiver.end_date
                    || waiver.end_date > self.maturity_date
            }) {
                return Err(CbContractError::InvalidChronology {
                    field: "issuer call waiver window".into(),
                });
            }
        }
        for put in &self.holder_puts {
            if put.start_date > put.end_date
                || put.start_date < self.issue_date
                || put.end_date > self.maturity_date
                || !put.price.is_finite()
                || put.price <= 0.0
            {
                return Err(CbContractError::InvalidChronology {
                    field: "holder put window".into(),
                });
            }
            if let Some(trigger) = &put.trigger {
                validate_trigger_rule(trigger)?;
            }
        }
        for reset in &self.resets {
            if reset.effective_date < self.issue_date
                || reset.effective_date > self.maturity_date
                || !reset.lower_bound.is_finite()
                || reset.lower_bound <= 0.0
                || reset
                    .upper_bound
                    .is_some_and(|upper| !upper.is_finite() || upper < reset.lower_bound)
            {
                return Err(CbContractError::InvalidNumber {
                    field: "reset bounds".into(),
                    rule: "positive and ordered".into(),
                });
            }
            if !reset.reset_price.is_finite() || reset.reset_price <= 0.0 {
                return Err(CbContractError::InvalidNumber {
                    field: "reset price".into(),
                    rule: "positive".into(),
                });
            }
            if reset
                .floor_ratio
                .is_some_and(|floor| !floor.is_finite() || floor <= 0.0)
            {
                return Err(CbContractError::InvalidNumber {
                    field: "reset floor ratio".into(),
                    rule: "positive".into(),
                });
            }
            if reset.statutory_floor.as_ref().is_some_and(|floor| {
                [
                    floor.audited_bps,
                    floor.par_floor,
                    floor.avg_20d_spot,
                    floor.prev_1d_spot,
                ]
                .into_iter()
                .flatten()
                .any(|value| !value.is_finite() || value < 0.0)
            }) {
                return Err(CbContractError::InvalidNumber {
                    field: "statutory reset floor".into(),
                    rule: "finite and non-negative".into(),
                });
            }
            if reset.statutory_floor.as_ref().is_some_and(|floor| {
                reset
                    .upper_bound
                    .is_some_and(|upper| floor.effective_floor() > upper)
            }) {
                return Err(CbContractError::InvalidNumber {
                    field: "statutory reset floor".into(),
                    rule: "legal floor must not exceed the upper bound".into(),
                });
            }
            if reset.floor_ratio.is_some_and(|floor| {
                reset
                    .upper_bound
                    .is_some_and(|upper| self.conversion.initial_price * floor > upper)
            }) {
                return Err(CbContractError::InvalidNumber {
                    field: "reset floor ratio".into(),
                    rule: "legal floor must not exceed the upper bound".into(),
                });
            }
            if let Some(trigger) = &reset.trigger {
                validate_trigger_rule(trigger)?;
            }
        }
        if self
            .default_terms
            .default_date
            .is_some_and(|date| date < self.issue_date || date > self.maturity_date)
        {
            return Err(CbContractError::InvalidChronology {
                field: "default date".into(),
            });
        }
        if !self.maturity_redemption_pct.is_finite() || self.maturity_redemption_pct <= 0.0 {
            return Err(CbContractError::InvalidNumber {
                field: "maturity_redemption_pct".into(),
                rule: "finite and positive".into(),
            });
        }
        if let Some(rule) = &self.make_whole {
            if !rule.valid_knots() {
                return Err(CbContractError::InvalidMakeWholeTable);
            }
            if rule.effective_date < self.issue_date || rule.effective_date > self.maturity_date {
                return Err(CbContractError::InvalidChronology {
                    field: "make-whole effective date".into(),
                });
            }
            if rule
                .ratio_cap
                .is_some_and(|cap| !cap.is_finite() || cap < 0.0)
            {
                return Err(CbContractError::InvalidNumber {
                    field: "make-whole ratio cap".into(),
                    rule: "finite and non-negative".into(),
                });
            }
        }
        for action in &self.corporate_actions {
            if action.date() < self.issue_date || action.date() > self.maturity_date {
                return Err(CbContractError::EventOutsideLifetime {
                    date: action.date(),
                });
            }
            action.validate()?;
        }
        for (index, action) in self.corporate_actions.iter().enumerate() {
            if self.corporate_actions[index + 1..]
                .iter()
                .any(|other| action.conflicts_on_same_date(other))
            {
                return Err(CbContractError::ConflictingEvents);
            }
        }
        Ok(ValidatedContractSpec {
            schema_version: self.schema_version,
            spec: self,
        })
    }

    pub fn has_floating_coupon(&self) -> bool {
        self.coupons.iter().any(|coupon| coupon.kind.is_floating())
    }
}

fn validate_trigger_rule(rule: &TriggerRule) -> Result<(), CbContractError> {
    if !rule.valid() {
        return Err(CbContractError::InvalidNumber {
            field: "trigger rule".into(),
            rule: "finite positive threshold and 1 <= required_days <= window_days".into(),
        });
    }
    Ok(())
}

/// Shared class, settlement and credit-support admission only. Backend-specific
/// validation must run at its own boundary before calling this helper.
pub(crate) fn admit_backend_contract(
    spec: &ConvertibleBondSpec,
    enable_extended_clauses: bool,
    has_mandatory_terms: bool,
) -> Result<(), crate::errors::CbPricingError> {
    use crate::errors::CbPricingError;
    let supported_class = if enable_extended_clauses || has_mandatory_terms {
        matches!(
            spec.instrument_class,
            InstrumentClass::PublicOffering
                | InstrumentClass::Exchangeable
                | InstrumentClass::MandatoryConversion
        )
    } else {
        matches!(spec.instrument_class, InstrumentClass::PublicOffering)
    };
    if !supported_class {
        return Err(CbPricingError::UnsupportedInstrumentClass(format!(
            "{:?}",
            spec.instrument_class
        )));
    }
    let supported_default_policy = if enable_extended_clauses {
        matches!(
            spec.default_terms.policy,
            DefaultResolutionPolicy::BondRecovery
                | DefaultResolutionPolicy::CashSettlement
                | DefaultResolutionPolicy::EquityAndBondRecovery
                | DefaultResolutionPolicy::StockSettlement
        )
    } else {
        spec.default_terms.policy.deterministic_supported()
    };
    if !supported_default_policy {
        return Err(CbPricingError::UnsupportedClause(
            "default resolution policy requires a dedicated settlement backend".into(),
        ));
    }
    if !enable_extended_clauses
        && (spec.credit_support.secured || spec.credit_support.guarantor.is_some())
    {
        return Err(CbPricingError::UnsupportedClause(
            "secured/guaranteed credit support requires an explicit recovery backend".into(),
        ));
    }
    Ok(())
}
