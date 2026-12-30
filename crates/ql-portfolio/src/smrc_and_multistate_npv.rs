//! Standardized Market Risk Capital (`SMRC`) engine and Multi-State Credit
//! Rating NPV Aggregator (`MultiStateNPVCalculator`).
//!
//! SMRC uses ORE-style maturity bands on supplied signed rows. FX rows
//! describe one notional per hedging set. The blended gross/net rule and
//! credit extension are local conventions.
//!
//! Both engines are fully generic over `T: Real` for forward (`Dual`) and reverse
//! (`TapeVar` / `ArenaTape`) automatic differentiation, and every fallible `<T: Real>`
//! entry point wraps execution in `ql_ad::TapeScope::rollback_on_err`.

use crate::risk_measures::dot;
use ql_ad::{Jet2Term, Real, ScaledJetCoeff as Wide, TapeScope};
use ql_math::sample_moments::{OrderedRiskSum, OrderedSum};
use std::borrow::Cow;
use std::collections::BTreeMap;
use thiserror::Error;

/// Errors returned by SMRC capital calculation and multi-state NPV aggregation.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum SmrcMultiStateError {
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("invalid currency code: '{0}'")]
    InvalidCurrency(String),
    #[error("missing FX conversion rate to '{base_ccy}' for '{ccy}'")]
    MissingFxRate { ccy: String, base_ccy: String },
    #[error("invalid FX rate for '{ccy}': must be finite and strictly positive")]
    InvalidFxRate { ccy: String },
    #[error("non-finite value in {0}")]
    NonFiniteInput(String),
    #[error("probability conservation violated: {0}")]
    InvalidProbabilities(String),
}

type Res<T> = Result<T, SmrcMultiStateError>;

const SMRC_MAJOR_CCYS: [&str; 6] = ["USD", "CAD", "EUR", "GBP", "JPY", "CHF"];

fn validate_iso_ccy(ccy: &str) -> Res<Cow<'_, str>> {
    let code = ccy.trim();
    if code.len() == 3 && code.bytes().all(|b| b.is_ascii_alphabetic()) {
        Ok(ascii_uppercase(code))
    } else {
        Err(SmrcMultiStateError::InvalidCurrency(ccy.to_string()))
    }
}

fn ascii_uppercase(text: &str) -> Cow<'_, str> {
    if text.bytes().any(|b| b.is_ascii_lowercase()) {
        Cow::Owned(text.to_ascii_uppercase())
    } else {
        Cow::Borrowed(text)
    }
}

fn validate_fx_map<T: Real>(fx_to_base: &BTreeMap<String, T>) -> Res<BTreeMap<String, T>> {
    let mut normalized = BTreeMap::new();
    for (ccy, &rate) in fx_to_base {
        let code = validate_iso_ccy(ccy)?.into_owned();
        if !rate.all_lanes_finite() || rate.val() <= 0.0 {
            return Err(SmrcMultiStateError::InvalidFxRate { ccy: code });
        }
        if normalized.insert(code, rate).is_some() {
            return Err(SmrcMultiStateError::InvalidInput(format!(
                "duplicate FX quote for '{ccy}'"
            )));
        }
    }
    Ok(normalized)
}

fn lookup_fx<T: Real>(code: &str, base_ccy: &str, fx_to_base: &BTreeMap<String, T>) -> Res<T> {
    if code == base_ccy {
        return Ok(T::one());
    }
    fx_to_base
        .get(code)
        .copied()
        .ok_or_else(|| SmrcMultiStateError::MissingFxRate {
            ccy: code.to_string(),
            base_ccy: base_ccy.to_string(),
        })
}

#[inline]
pub(crate) fn abs_ad<T: Real>(x: T, smooth_eps: f64) -> T {
    if smooth_eps == 0. {
        return x.abs();
    }
    // Rationalize hypot(x, eps) - eps before rounding to cash units.
    let scale = x.val().abs().max(smooth_eps);
    let r = Wide::from_f64((x.val() / scale).hypot(smooth_eps / scale)) * scale;
    let v = Wide::from_f64(x.val());
    let relative = Wide::from_f64(smooth_eps) / r;
    let value = (v * v / (r + Wide::from_f64(smooth_eps))).to_f64();
    let g = v / r;
    let h = relative * relative / r;
    if T::derivative_order() > 2 {
        // Write the new radius as r + g·dx + d. Squaring both sides
        // gives 2r·d = (eps/r)² dx² − 2g·dx·d − d². Each substitution
        // recovers another order without subtracting nearly equal radii.
        let dx = x - x.val();
        let mut d = T::zero();
        for _ in 1..T::derivative_order() {
            d = T::sum_products(&[
                (h * 0.5, [dx, dx]),
                (-g / r, [dx, d]),
                (Wide::from_f64(-0.5) / r, [d, d]),
            ]);
        }
        return T::from_f64(value) + T::sum_products(&[(g, [dx]), (Wide::from_f64(1.), [d])]);
    }
    T::lift_jet2(
        &[x],
        value,
        &Jet2Term {
            grad: [g],
            hess: [[h]],
        },
    )
}

#[inline]
fn pos_part_ad<T: Real>(x: T) -> T {
    if x.val() > 0.0 { x } else { T::zero() }
}

// ===========================================================================
// 1. ORE Standardized Market Risk Capital (SMRC) Calculator
// ===========================================================================

/// Regulatory asset class bucket for ORE SMRC capital aggregation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SmrcAssetClass {
    InterestRate,
    ForeignExchange,
    Equity,
    Commodity,
    Credit,
}

/// Supported instrument types for [`SmrcCapitalCalculator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SmrcTradeKind {
    IrSwap,
    FxForward,
    FxOption,
    EquityForward,
    EquityOption,
    CommodityForward,
    CommoditySwap,
    CreditDefaultSwap,
}

impl SmrcTradeKind {
    /// Maps each supported instrument kind to its [`SmrcAssetClass`].
    #[inline]
    pub fn asset_class(self) -> SmrcAssetClass {
        match self {
            Self::IrSwap => SmrcAssetClass::InterestRate,
            Self::FxForward | Self::FxOption => SmrcAssetClass::ForeignExchange,
            Self::EquityForward | Self::EquityOption => SmrcAssetClass::Equity,
            Self::CommodityForward | Self::CommoditySwap => SmrcAssetClass::Commodity,
            Self::CreditDefaultSwap => SmrcAssetClass::Credit,
        }
    }
}

fn is_major_ccy(ccy: &str) -> bool {
    SMRC_MAJOR_CCYS.contains(&ascii_uppercase(ccy.trim()).as_ref())
}

fn smrc_band_and_weight(
    kind: SmrcTradeKind,
    maturity_years: f64,
    notional_ccy: &str,
    secondary_ccy: Option<&str>,
    is_investment_grade: bool,
) -> (&'static str, f64) {
    match kind {
        SmrcTradeKind::IrSwap => {
            if maturity_years < 0.25 {
                ("IR_<3M", 0.0)
            } else if maturity_years < 0.5 {
                ("IR_3M_6M", 0.005)
            } else if maturity_years < 0.75 {
                ("IR_6M_9M", 0.0075)
            } else if maturity_years < 1.0 {
                ("IR_9M_1Y", 0.01)
            } else if maturity_years < 2.0 {
                ("IR_1Y_2Y", 0.015)
            } else if maturity_years < 3.0 {
                ("IR_2Y_3Y", 0.02)
            } else if maturity_years < 5.0 {
                ("IR_3Y_5Y", 0.03)
            } else if maturity_years < 10.0 {
                ("IR_5Y_10Y", 0.04)
            } else if maturity_years < 15.0 {
                ("IR_10Y_15Y", 0.045)
            } else if maturity_years < 20.0 {
                ("IR_15Y_20Y", 0.05)
            } else if maturity_years < 25.0 {
                ("IR_20Y_25Y", 0.055)
            } else {
                ("IR_>=25Y", 0.06)
            }
        }
        SmrcTradeKind::FxForward | SmrcTradeKind::FxOption => {
            let primary_major = is_major_ccy(notional_ccy);
            let secondary_major = secondary_ccy.is_none_or(is_major_ccy);
            if primary_major && secondary_major {
                ("FX_MAJOR", 0.06)
            } else {
                ("FX_MINOR", 0.20)
            }
        }
        SmrcTradeKind::EquityForward | SmrcTradeKind::EquityOption => ("EQ_FLAT", 0.25),
        SmrcTradeKind::CommodityForward | SmrcTradeKind::CommoditySwap => ("COM_FLAT", 0.20),
        SmrcTradeKind::CreditDefaultSwap => {
            if !is_investment_grade {
                ("CR_HY", 0.12)
            } else if maturity_years < 1.0 {
                ("CR_IG_<1Y", 0.02)
            } else if maturity_years < 2.0 {
                ("CR_IG_1Y_2Y", 0.03)
            } else if maturity_years < 3.0 {
                ("CR_IG_2Y_3Y", 0.05)
            } else if maturity_years < 5.0 {
                ("CR_IG_3Y_5Y", 0.06)
            } else if maturity_years < 10.0 {
                ("CR_IG_5Y_10Y", 0.07)
            } else if maturity_years < 15.0 {
                ("CR_IG_10Y_15Y", 0.075)
            } else if maturity_years < 20.0 {
                ("CR_IG_15Y_20Y", 0.08)
            } else if maturity_years < 25.0 {
                ("CR_IG_20Y_25Y", 0.085)
            } else {
                ("CR_IG_>=25Y", 0.09)
            }
        }
    }
}

/// Returns the ORE SMRC maturity-band supervisory risk weight for `kind`.
pub fn smrc_supervisory_risk_weight(
    kind: SmrcTradeKind,
    maturity_years: f64,
    notional_ccy: &str,
    secondary_ccy: Option<&str>,
    is_investment_grade: bool,
) -> f64 {
    smrc_band_and_weight(
        kind,
        maturity_years,
        notional_ccy,
        secondary_ccy,
        is_investment_grade,
    )
    .1
}

/// Within-hedging-set directional netting formula for [`SmrcCapitalCalculator`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SmrcNettingRule {
    /// Convex combination `net_weight * |sum W_i| + gross_weight * sum |W_i|`
    /// with `net_weight >= 0`, `gross_weight >= 0`, `net_weight + gross_weight = 1`.
    /// Default is `0.4 * Net + 0.6 * Gross` (40% directional offset, 60% gross regulatory floor).
    BlendedNetGross { net_weight: f64, gross_weight: f64 },
    /// Supervisory NGR offset formula `Gross * (gross_floor + (1 - gross_floor) * NGR)`,
    /// which algebraically equals `gross_floor * Gross + (1 - gross_floor) * Net` with
    /// `gross_floor in [0, 1]` and zero singularity when `Gross == 0`.
    SupervisoryOffset { gross_floor: f64 },
}

impl Default for SmrcNettingRule {
    fn default() -> Self {
        Self::BlendedNetGross {
            net_weight: 0.4,
            gross_weight: 0.6,
        }
    }
}

impl SmrcNettingRule {
    fn validated_weights(self) -> Res<(f64, f64)> {
        match self {
            Self::BlendedNetGross {
                net_weight,
                gross_weight,
            } => {
                if !net_weight.is_finite()
                    || !gross_weight.is_finite()
                    || net_weight < 0.0
                    || gross_weight < 0.0
                    || (net_weight + gross_weight - 1.0).abs() > 1e-12
                {
                    return Err(SmrcMultiStateError::InvalidConfig(
                        "BlendedNetGross weights must be finite, non-negative, and sum to 1"
                            .to_string(),
                    ));
                }
                Ok((net_weight, gross_weight))
            }
            Self::SupervisoryOffset { gross_floor } => {
                if !gross_floor.is_finite() || !(0.0..=1.0).contains(&gross_floor) {
                    return Err(SmrcMultiStateError::InvalidConfig(
                        "SupervisoryOffset gross_floor must be finite and lie in [0, 1]"
                            .to_string(),
                    ));
                }
                Ok((1.0 - gross_floor, gross_floor))
            }
        }
    }
}

/// Configuration for [`SmrcCapitalCalculator`].
#[derive(Clone, Debug, PartialEq)]
pub struct SmrcCapitalConfig {
    pub base_currency: String,
    pub netting_rule: SmrcNettingRule,
    /// Optional smooth-abs parameter $\epsilon \ge 0$ (`0.0` for exact regulatory piecewise-linear abs).
    pub smooth_abs_eps: f64,
    /// Risk-weighted-asset conversion multiplier (default `12.5`, i.e. 8% capital ratio).
    pub rwa_multiplier: f64,
}

impl Default for SmrcCapitalConfig {
    fn default() -> Self {
        Self {
            base_currency: "USD".to_string(),
            netting_rule: SmrcNettingRule::default(),
            smooth_abs_eps: 0.0,
            rwa_multiplier: 12.5,
        }
    }
}

/// Trade input row for [`SmrcCapitalCalculator`].
#[derive(Clone, Debug, PartialEq)]
pub struct SmrcTradeInput<T: Real = f64> {
    pub trade_id: String,
    pub netting_set_id: String,
    pub trade_kind: SmrcTradeKind,
    /// Hedging-set / underlying identifier (e.g. `"USD-SOFR"`, `"EURUSD"`, `"SPX"`, `"WTI"`, `"ACME"`).
    pub hedging_set: String,
    /// Signed notional in `notional_ccy` (`+` long / floating payer / bought, `-` short / receiver / sold).
    pub signed_notional: T,
    /// ISO currency of `signed_notional`.
    pub notional_ccy: String,
    /// Optional second currency for FX trades (`FxForward` / `FxOption`) to classify major vs minor pairs.
    pub secondary_ccy: Option<String>,
    /// Trade mark-to-market present value in `npv_ccy`.
    pub npv: T,
    /// ISO currency of `npv`.
    pub npv_ccy: String,
    /// Remaining maturity in years (`>= 0`).
    pub maturity_years: f64,
    /// Credit quality indicator for `CreditDefaultSwap` (`true` = IG / qualifying, `false` = HY).
    pub is_investment_grade: bool,
}

impl<T: Real> SmrcTradeInput<T> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        trade_id: impl Into<String>,
        netting_set_id: impl Into<String>,
        trade_kind: SmrcTradeKind,
        hedging_set: impl Into<String>,
        signed_notional: T,
        notional_ccy: impl Into<String>,
        maturity_years: f64,
    ) -> Self {
        let ccy = notional_ccy.into();
        Self {
            trade_id: trade_id.into(),
            netting_set_id: netting_set_id.into(),
            trade_kind,
            hedging_set: hedging_set.into(),
            signed_notional,
            npv_ccy: ccy.clone(),
            notional_ccy: ccy,
            secondary_ccy: None,
            npv: T::zero(),
            maturity_years,
            is_investment_grade: true,
        }
    }

    pub fn with_secondary_ccy(mut self, ccy: impl Into<String>) -> Self {
        self.secondary_ccy = Some(ccy.into());
        self
    }

    pub fn with_npv(mut self, npv: T, npv_ccy: impl Into<String>) -> Self {
        self.npv = npv;
        self.npv_ccy = npv_ccy.into();
        self
    }

    pub fn with_investment_grade(mut self, is_ig: bool) -> Self {
        self.is_investment_grade = is_ig;
        self
    }
}

/// Hedging-set / maturity-band capital breakdown row inside [`SmrcCapitalReport`].
#[derive(Clone, Debug, PartialEq)]
pub struct SmrcBucketReport<T: Real = f64> {
    pub netting_set_id: String,
    pub asset_class: SmrcAssetClass,
    pub hedging_set: String,
    pub maturity_band: String,
    pub risk_weight: f64,
    pub net_signed_notional_base: T,
    pub gross_notional_base: T,
    pub net_weighted_charge: T,
    pub gross_weighted_charge: T,
    /// Net charge divided by gross charge (one for zero gross). Applying
    /// smooth absolute values before summing can make this exceed one.
    pub net_to_gross_ratio: T,
    pub capital_charge: T,
}

/// Per-netting-set SMRC capital breakdown inside [`SmrcCapitalReport`].
#[derive(Clone, Debug, PartialEq)]
pub struct SmrcNettingSetReport<T: Real = f64> {
    pub netting_set_id: String,
    pub trade_count: usize,
    pub total_npv_base: T,
    pub gross_charge: T,
    pub net_charge: T,
    pub total_capital: T,
    pub asset_class_capital: BTreeMap<SmrcAssetClass, T>,
}

/// Complete ORE SMRC portfolio capital report in `base_currency`.
#[derive(Clone, Debug, PartialEq)]
pub struct SmrcCapitalReport<T: Real = f64> {
    pub base_currency: String,
    pub buckets: Vec<SmrcBucketReport<T>>,
    pub netting_sets: BTreeMap<String, SmrcNettingSetReport<T>>,
    pub asset_class_capital: BTreeMap<SmrcAssetClass, T>,
    pub total_gross_charge: T,
    pub total_net_charge: T,
    pub total_capital: T,
    pub total_rwa: T,
}

// Keep the low part of each conversion until the signed hedge is
// netted. For active positions contract changes before rounding them.
#[derive(Default)]
struct ConvertedCash<T: Real> {
    cash: OrderedSum<f64>,
    changes: Vec<(Wide, [T; 2])>,
}

impl<T: Real> ConvertedCash<T> {
    fn add(&mut self, value: T, fx: T) {
        let v = value.val();
        let base = v * fx.val();
        self.cash.add(base);
        if fx.val() != 1. {
            let low = v.mul_add(fx.val(), -base);
            if low != 0. {
                self.cash.add(low);
            }
        }
        // (v−v₀)f + v₀(f−f₀) includes the mixed derivative once.
        if value.has_nonzero_derivative_lanes() {
            self.changes.push((Wide::from_f64(1.), [value - v, fx]));
        }
        if fx.has_nonzero_derivative_lanes() && v != 0. {
            self.changes
                .push((Wide::from_f64(v), [fx - fx.val(), T::one()]));
        }
    }

    fn value(&self) -> T {
        let base = T::from_f64(self.cash.value());
        if self.changes.is_empty() {
            base
        } else {
            base + T::sum_products(&self.changes)
        }
    }
}

#[derive(Default)]
struct CapitalTotals<T: Real> {
    gross: OrderedRiskSum<T>,
    net: OrderedRiskSum<T>,
    capital: OrderedRiskSum<T>,
    assets: BTreeMap<SmrcAssetClass, OrderedRiskSum<T>>,
}
impl<T: Real> CapitalTotals<T> {
    fn add(&mut self, class: SmrcAssetClass, gross: T, net: T, capital: T) {
        self.gross.add(gross);
        self.net.add(net);
        self.capital.add(capital);
        self.assets.entry(class).or_default().add(capital);
    }
    fn by_class(self) -> BTreeMap<SmrcAssetClass, T> {
        self.assets
            .into_iter()
            .map(|(class, capital)| (class, capital.value()))
            .collect()
    }
}

/// ORE Standardized Market Risk Capital (`SMRC`) calculator.
#[derive(Clone, Debug, PartialEq)]
pub struct SmrcCapitalCalculator {
    config: SmrcCapitalConfig,
    net_weight: f64,
    gross_weight: f64,
}

impl SmrcCapitalCalculator {
    /// Constructs and validates an [`SmrcCapitalCalculator`].
    pub fn try_new(mut config: SmrcCapitalConfig) -> Res<Self> {
        config.base_currency = validate_iso_ccy(&config.base_currency)?.into_owned();
        let (net_weight, gross_weight) = config.netting_rule.validated_weights()?;
        if !config.smooth_abs_eps.is_finite() || config.smooth_abs_eps < 0.0 {
            return Err(SmrcMultiStateError::InvalidConfig(
                "smooth_abs_eps must be finite and non-negative".to_string(),
            ));
        }
        if !config.rwa_multiplier.is_finite() || config.rwa_multiplier <= 0.0 {
            return Err(SmrcMultiStateError::InvalidConfig(
                "rwa_multiplier must be finite and strictly positive".to_string(),
            ));
        }
        Ok(Self {
            config,
            net_weight,
            gross_weight,
        })
    }

    pub fn config(&self) -> &SmrcCapitalConfig {
        &self.config
    }

    /// Evaluates SMRC market risk capital across `trades` converted into `base_currency`.
    pub fn try_evaluate<T: Real>(
        &self,
        trades: &[SmrcTradeInput<T>],
        fx_to_base: &BTreeMap<String, T>,
    ) -> Res<SmrcCapitalReport<T>> {
        TapeScope::rollback_on_err(|| {
            let fx_norm = validate_fx_map(fx_to_base)?;
            let base = &self.config.base_currency;
            let eps = self.config.smooth_abs_eps;

            type BucketKey<'a> = (&'a str, SmrcAssetClass, Cow<'a, str>, &'static str);
            struct BucketAccum<T: Real> {
                risk_weight: f64,
                net_signed_notional: ConvertedCash<T>,
                gross_notional: OrderedRiskSum<T>,
                gross_weighted: OrderedRiskSum<T>,
            }

            let mut bucket_map: BTreeMap<BucketKey<'_>, BucketAccum<T>> = BTreeMap::new();
            let mut ns_meta: BTreeMap<&str, (usize, ConvertedCash<T>, CapitalTotals<T>)> =
                BTreeMap::new();

            for tr in trades {
                let tid = tr.trade_id.trim();
                let nsid = tr.netting_set_id.trim();
                let hset = tr.hedging_set.trim();
                if tid.is_empty() || nsid.is_empty() || hset.is_empty() {
                    return Err(SmrcMultiStateError::InvalidInput(
                        "trade_id, netting_set_id, and hedging_set must be non-empty".to_string(),
                    ));
                }
                if !tr.signed_notional.all_lanes_finite() {
                    return Err(SmrcMultiStateError::NonFiniteInput(format!(
                        "trade '{tid}' signed_notional"
                    )));
                }
                if !tr.npv.all_lanes_finite() {
                    return Err(SmrcMultiStateError::NonFiniteInput(format!(
                        "trade '{tid}' npv"
                    )));
                }
                if !tr.maturity_years.is_finite() || tr.maturity_years < 0.0 {
                    return Err(SmrcMultiStateError::InvalidInput(format!(
                        "trade '{tid}' maturity_years must be finite and non-negative"
                    )));
                }

                let notional_ccy = validate_iso_ccy(&tr.notional_ccy)?;
                let secondary_ccy = match &tr.secondary_ccy {
                    Some(c) => Some(validate_iso_ccy(c)?),
                    None => None,
                };
                let fx_notional = lookup_fx(&notional_ccy, base, &fx_norm)?;
                let fx_npv = if tr.npv_ccy == tr.notional_ccy {
                    fx_notional
                } else {
                    lookup_fx(&validate_iso_ccy(&tr.npv_ccy)?, base, &fx_norm)?
                };

                let (band_label, rw) = smrc_band_and_weight(
                    tr.trade_kind,
                    tr.maturity_years,
                    &notional_ccy,
                    secondary_ccy.as_deref(),
                    tr.is_investment_grade,
                );
                let asset_class = tr.trade_kind.asset_class();
                let notional_base = tr.signed_notional * fx_notional;
                let weighted = notional_base * T::from_f64(rw);

                let (count, npvs, _) = ns_meta.entry(nsid).or_default();
                *count += 1;
                npvs.add(tr.npv, fx_npv);
                let key = (nsid, asset_class, ascii_uppercase(hset), band_label);
                let acc = bucket_map.entry(key).or_insert_with(|| BucketAccum {
                    risk_weight: rw,
                    net_signed_notional: ConvertedCash::default(),
                    gross_notional: OrderedRiskSum::default(),
                    gross_weighted: OrderedRiskSum::default(),
                });
                acc.net_signed_notional.add(tr.signed_notional, fx_notional);
                acc.gross_notional.add(abs_ad(notional_base, eps));
                acc.gross_weighted.add(abs_ad(weighted, eps));
            }

            let w_net = T::from_f64(self.net_weight);
            let w_gross = T::from_f64(self.gross_weight);

            let mut buckets = Vec::with_capacity(bucket_map.len());
            let mut totals = CapitalTotals::default();

            for ((nsid, asset_class, hedging_set, maturity_band), acc) in bucket_map {
                let net_signed_notional_base = acc.net_signed_notional.value();
                // All positions in the maturity band have one weight.
                // Apply it after the signed hedge has been netted.
                let net_weighted = net_signed_notional_base * acc.risk_weight;
                let gross_notional = acc.gross_notional.value();
                let gross_charge = acc.gross_weighted.value();
                if ![
                    net_signed_notional_base,
                    gross_notional,
                    net_weighted,
                    gross_charge,
                ]
                .iter()
                .all(Real::all_lanes_finite)
                {
                    return Err(SmrcMultiStateError::NonFiniteInput(format!(
                        "netting set '{nsid}' SMRC notionals"
                    )));
                }
                let net_charge = abs_ad(net_weighted, eps);
                let ngr = if gross_charge.val() > 0.0 {
                    let ratio = net_charge / gross_charge;
                    if eps == 0. && ratio.val() > 1.0 {
                        T::one()
                    } else {
                        ratio
                    }
                } else {
                    T::one()
                };
                let capital = w_net * net_charge + w_gross * gross_charge;

                totals.add(asset_class, gross_charge, net_charge, capital);
                if let Some((_, _, ns)) = ns_meta.get_mut(nsid) {
                    ns.add(asset_class, gross_charge, net_charge, capital);
                }

                buckets.push(SmrcBucketReport {
                    netting_set_id: nsid.to_string(),
                    asset_class,
                    hedging_set: hedging_set.into_owned(),
                    maturity_band: maturity_band.to_string(),
                    risk_weight: acc.risk_weight,
                    net_signed_notional_base,
                    gross_notional_base: gross_notional,
                    net_weighted_charge: net_charge,
                    gross_weighted_charge: gross_charge,
                    net_to_gross_ratio: ngr,
                    capital_charge: capital,
                });
            }

            let netting_sets: BTreeMap<_, _> = ns_meta
                .into_iter()
                .map(|(id, (trade_count, npvs, ns))| {
                    (
                        id.to_string(),
                        SmrcNettingSetReport {
                            netting_set_id: id.to_string(),
                            trade_count,
                            total_npv_base: npvs.value(),
                            gross_charge: ns.gross.value(),
                            net_charge: ns.net.value(),
                            total_capital: ns.capital.value(),
                            asset_class_capital: ns.by_class(),
                        },
                    )
                })
                .collect();
            let total_gross_charge = totals.gross.value();
            let total_net_charge = totals.net.value();
            let total_capital = totals.capital.value();
            let asset_class_capital = totals.by_class();
            let total_rwa = total_capital * T::from_f64(self.config.rwa_multiplier);
            if ![
                total_capital,
                total_rwa,
                total_net_charge,
                total_gross_charge,
            ]
            .iter()
            .all(Real::all_lanes_finite)
                || buckets
                    .iter()
                    .any(|b| !b.net_to_gross_ratio.all_lanes_finite())
                || !asset_class_capital.values().all(Real::all_lanes_finite)
                || netting_sets.values().any(|ns| {
                    ![
                        ns.total_npv_base,
                        ns.gross_charge,
                        ns.net_charge,
                        ns.total_capital,
                    ]
                    .iter()
                    .all(Real::all_lanes_finite)
                        || !ns.asset_class_capital.values().all(Real::all_lanes_finite)
                })
            {
                return Err(SmrcMultiStateError::NonFiniteInput(
                    "SMRC capital output".to_string(),
                ));
            }

            Ok(SmrcCapitalReport {
                base_currency: base.clone(),
                buckets,
                netting_sets,
                asset_class_capital,
                total_gross_charge,
                total_net_charge,
                total_capital,
                total_rwa,
            })
        })
    }
}

// ===========================================================================
// 2. Multi-State Credit Rating NPV Aggregator & Portfolio Cube
// ===========================================================================

type ConvertedMark<T> = (Wide, [T; 3]);

fn base_cash<T: Real>(amount: T) -> ConvertedMark<T> {
    (Wide::from_f64(1.), [amount, T::one(), T::one()])
}

// Compute the payout and its movement from the same unrounded cash.
// For unsecured positions, E − LGD (E−C) = C + R (E−C). Carry the
// smaller coefficient so a tiny recovery or loss survives rounding.
fn settle_cash<T: Real>(
    initial: &[ConvertedMark<T>],
    exposure: &[ConvertedMark<T>],
    collateral: &[ConvertedMark<T>],
    recovery: T,
    lgd: T,
    adjustment: T,
) -> (T, T) {
    let (anchor, factor) = if recovery.val().abs() <= lgd.val().abs() {
        (collateral, recovery)
    } else {
        (exposure, -lgd)
    };
    let scaled = |factor, (w, [amount, multiplier, fx]): ConvertedMark<T>| {
        (w, [amount, multiplier, fx, factor])
    };
    let mut terms =
        Vec::with_capacity(anchor.len() + exposure.len() + collateral.len() + initial.len() + 1);
    for (cash, scale) in [
        (anchor, T::one()),
        (exposure, factor),
        (collateral, -factor),
    ] {
        terms.extend(cash.iter().map(|&term| scaled(scale, term)));
    }
    terms.push(scaled(T::one(), base_cash(adjustment)));
    let value = T::sum_products(&terms);
    terms.extend(initial.iter().map(|&term| scaled(-T::one(), term)));
    (value, T::sum_products(&terms))
}

/// Optional CSA collateralization specification for a netting set.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiStateCsaSpec<T: Real = f64> {
    /// Counterparty posting threshold $H_{\text{rcv}} \ge 0$.
    pub threshold_receive: T,
    /// Bank posting threshold $H_{\text{pay}} \ge 0$.
    pub threshold_pay: T,
    /// Minimum transfer amount. A call or post reaching this amount settles in full.
    pub mta: T,
    /// Independent amount already held separately from variation margin ($\ge 0$).
    pub independent_amount: T,
    /// Optional explicit collateral balance $C_0$ already held prior to migration shock.
    /// Includes independent amounts. When absent, derive a single variation
    /// margin transfer from zero against the initial mark and add held IA.
    pub initial_collateral: Option<T>,
}

impl<T: Real> MultiStateCsaSpec<T> {
    pub fn new(threshold_receive: T, threshold_pay: T, mta: T, independent_amount: T) -> Self {
        Self {
            threshold_receive,
            threshold_pay,
            mta,
            independent_amount,
            initial_collateral: None,
        }
    }

    pub fn with_initial_collateral(mut self, collateral: T) -> Self {
        self.initial_collateral = Some(collateral);
        self
    }

    fn validate(&self, label: &str) -> Res<()> {
        let fields = [
            ("threshold_receive", self.threshold_receive),
            ("threshold_pay", self.threshold_pay),
            ("mta", self.mta),
            ("independent_amount", self.independent_amount),
        ];
        for (name, val) in fields {
            if !val.all_lanes_finite() {
                return Err(SmrcMultiStateError::NonFiniteInput(format!(
                    "{label}.{name}"
                )));
            }
            if val.val() < 0.0 {
                return Err(SmrcMultiStateError::InvalidConfig(format!(
                    "{label}.{name} must be non-negative"
                )));
            }
        }
        if let Some(c0) = self.initial_collateral
            && !c0.all_lanes_finite()
        {
            return Err(SmrcMultiStateError::NonFiniteInput(format!(
                "{label}.initial_collateral"
            )));
        }
        Ok(())
    }

    // Keep the balance in original currencies until close-out. A
    // small threshold can vanish in C even when the loss is material.
    fn collateral(
        &self,
        initial: &[ConvertedMark<T>],
        closeout: &[ConvertedMark<T>],
        exposure: T,
    ) -> (T, T, T, Vec<ConvertedMark<T>>) {
        let cash = if let Some(balance) = self.initial_collateral {
            vec![base_cash(balance)]
        } else {
            let call = T::sum_products(initial).val() >= 0.;
            let threshold = if call {
                self.threshold_receive
            } else {
                -self.threshold_pay
            };
            let mut terms = initial.to_vec();
            terms.push(base_cash(-threshold));
            let transfer = T::sum_products(&terms);
            let due = if call {
                transfer.val()
            } else {
                -transfer.val()
            };
            if due <= 0. || due < self.mta.val() {
                terms.clear();
            }
            terms.push(base_cash(self.independent_amount));
            terms
        };
        let balance = T::sum_products(&cash);
        let mut terms = closeout.to_vec();
        terms.extend(cash.iter().map(|&(w, x)| (-w, x)));
        let unsecured = pos_part_ad(T::sum_products(&terms));
        let ratio = if exposure.val() > 0. {
            unsecured / exposure
        } else if unsecured.val() > 0. {
            T::one()
        } else {
            T::zero()
        };
        (balance, unsecured, ratio, cash)
    }
}

/// Transition probability input for a netting set across $K \ge 2$ credit states.
#[derive(Clone, Debug, PartialEq)]
pub enum MultiStateTransitionInput<T: Real = f64> {
    /// Direct probability vector $p_{s_0 \to s}(t)$ of length $K$ with $p_s \ge 0$ and $\sum_s p_s = 1$.
    ProbabilityVector(Vec<T>),
    /// Full $K \times K$ transition matrix $P(t)$ with absorbing final state $K - 1$;
    /// row `initial_state` is extracted.
    TransitionMatrix(Vec<Vec<T>>),
}

/// Per-netting-set rating state and transition configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiStateNettingSetConfig<T: Real = f64> {
    /// Current rating state index $s_0 \in \{0, \dots, K - 1\}$.
    pub initial_state: usize,
    pub transition: MultiStateTransitionInput<T>,
    /// Optional CSA collateral terms overriding the aggregator default.
    pub csa: Option<MultiStateCsaSpec<T>>,
}

/// Trade-level state-contingent valuation across $K$ credit rating states.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiStateTradeValuation<T: Real = f64> {
    pub trade_id: String,
    pub netting_set_id: String,
    /// State-contingent NPVs in trade currency:
    /// - length `K` when `recovery_rate` is `None` (explicit value for all states including absorbed default `K-1`);
    /// - length `K - 1` (non-default states `0..K-1`) when `recovery_rate` is `Some(R_i)`.
    pub state_npvs: Vec<T>,
    /// Optional recovery rate $R_i \in [0, 1]$ used to compute absorbed default state $K - 1$
    /// at the netted close-out level: $V_{\text{NS}, K-1} = E_{\text{NS}} - (1 - \bar{R}) (E_{\text{NS}} - C_0)^+$
    /// where $E_{\text{NS}} = \sum_{i \in \text{NS}} E_i$ and $E_i$ defaults to $V_{i, s_0}$.
    /// In a mixed set, recovery trades carry absolute exposure weights.
    /// An explicit payout contributes its amount and positive exposure to
    /// the recovery numerator and denominator only for a positive exposure.
    /// In an all-explicit set a CSA scales the default movement only
    /// for positive net initial value. A nonpositive mark provides no
    /// recovery fraction, so the supplied payouts stand.
    pub recovery_rate: Option<T>,
    /// Optional explicit close-out exposure $E_i$ in trade currency.
    /// Requires a recovery rate, as full-state rows specify their own default payout.
    pub default_exposure_override: Option<T>,
    /// Trade multiplier (default `1.0`, matching ORE `MultiStateNPVCalculator`).
    pub multiplier: T,
    /// FX conversion rate into portfolio base currency (default `1.0`).
    pub fx_to_base: T,
}

impl<T: Real> MultiStateTradeValuation<T> {
    /// Creates a trade valuation specifying all $K$ state NPVs explicitly (including default state $K - 1$).
    pub fn from_full_states(
        trade_id: impl Into<String>,
        netting_set_id: impl Into<String>,
        state_npvs: Vec<T>,
    ) -> Self {
        Self {
            trade_id: trade_id.into(),
            netting_set_id: netting_set_id.into(),
            state_npvs,
            recovery_rate: None,
            default_exposure_override: None,
            multiplier: T::one(),
            fx_to_base: T::one(),
        }
    }

    /// Creates a trade valuation from the $K - 1$ non-default rating curve NPVs and an
    /// absorbed-default recovery rate $R_i \in [0, 1]$.
    pub fn from_non_default_and_recovery(
        trade_id: impl Into<String>,
        netting_set_id: impl Into<String>,
        non_default_state_npvs: Vec<T>,
        recovery_rate: T,
    ) -> Self {
        Self {
            trade_id: trade_id.into(),
            netting_set_id: netting_set_id.into(),
            state_npvs: non_default_state_npvs,
            recovery_rate: Some(recovery_rate),
            default_exposure_override: None,
            multiplier: T::one(),
            fx_to_base: T::one(),
        }
    }

    pub fn with_default_exposure(mut self, exposure: T) -> Self {
        self.default_exposure_override = Some(exposure);
        self
    }

    pub fn with_multiplier(mut self, multiplier: T) -> Self {
        self.multiplier = multiplier;
        self
    }

    pub fn with_fx_to_base(mut self, fx_to_base: T) -> Self {
        self.fx_to_base = fx_to_base;
        self
    }

    fn cash(&self, mark: T) -> ConvertedMark<T> {
        (Wide::from_f64(1.), [mark, self.multiplier, self.fx_to_base])
    }

    fn in_base(&self, mark: T) -> T {
        if self.fx_to_base.val() == 1. && !self.fx_to_base.has_nonzero_derivative_lanes() {
            mark * self.multiplier
        } else {
            T::sum_products(&[self.cash(mark)])
        }
    }

    fn movement(&self, mark: T, initial: T) -> T {
        if !mark.has_nonzero_derivative_lanes() && !initial.has_nonzero_derivative_lanes() {
            let (a, b) = (mark.val(), initial.val());
            let delta = a - b;
            // FastTwoSum residual test. Reuse an exact passive difference.
            let exact = if a.abs() >= b.abs() {
                a - delta == b
            } else {
                b + delta == a
            };
            if exact {
                return self.in_base(T::from_f64(delta));
            }
        }
        T::sum_products(&[self.cash(mark), self.cash(-initial)])
    }
}

/// Component migration risk attribution for one trade inside a netting set.
/// With fixed collateral terms these additive allocations can differ from
/// derivatives with respect to the trade multipliers.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiStateTradeAttribution<T: Real = f64> {
    pub trade_id: String,
    /// Collateral-adjusted state NPVs in base currency (length `K`).
    pub effective_state_npvs: Vec<T>,
    /// Trade migration P&L vector $v_{i, s} - v_{i, s_0}$ (length `K`).
    pub migration_pnl_by_state: Vec<T>,
    /// Trade expected migration valuation adjustment $\sum_s p_s (v_{i, s} - v_{i, s_0})$.
    pub expected_migration_adjustment: T,
    /// Trade Euler / component attribution to netting-set discrete migration VaR.
    pub var_attribution: T,
    /// Trade Euler / component attribution to netting-set discrete migration Expected Shortfall.
    pub expected_shortfall_attribution: T,
}

/// Netting-set multi-state valuation and credit migration risk report.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiStateNettingSetReport<T: Real = f64> {
    pub netting_set_id: String,
    pub initial_state: usize,
    pub transition_probabilities: Vec<T>,
    /// Uncollateralized summed netting-set NPV per credit state (length `K`).
    pub raw_state_npvs: Vec<T>,
    /// Effective netting-set NPV per credit state after optional CSA collateralization (length `K`).
    pub state_npvs: Vec<T>,
    /// Held CSA collateral balance $C_0$ (`0` when uncollateralized).
    pub collateral_held: T,
    /// Uncollateralized default exposure ratio $(E_{\text{NS}} - C_0)^+ / E_{\text{NS}}$
    /// (`1` when uncollateralized; may exceed `1` when $C_0 < 0$ unsegregated VM is posted).
    /// For nonpositive net exposure with a CSA, the indicator of positive
    /// unsecured exposure is reported in place of division. This indicator
    /// is informational and does not scale explicit payouts.
    pub uncollateralized_default_ratio: T,
    /// Movements are netted before rounding the separate cash balances.
    /// Migration P&L vector $\Delta V_s = V_{\text{net}, s} - V_{\text{net}, s_0}$ (length `K`).
    pub migration_pnl_by_state: Vec<T>,
    /// Migration loss vector $L_s = -\Delta V_s$ (length `K`).
    pub migration_loss_by_state: Vec<T>,
    /// Current rating-state netting-set value $V_{\text{net}, s_0}$.
    pub initial_state_npv: T,
    /// Probability-weighted expected netting-set value $\sum_s p_s V_{\text{net}, s}$.
    pub expected_npv: T,
    /// Probability-weighted expected migration valuation adjustment $\sum_s p_s \Delta V_s$.
    pub expected_migration_adjustment: T,
    /// Exact discrete migration Value-at-Risk at confidence $\alpha$.
    pub migration_var: T,
    /// Exact discrete migration Expected Shortfall at confidence $\alpha$.
    pub migration_expected_shortfall: T,
    /// Exact discrete ES tail probability weights $w_s^{\text{ES}}$ ($\sum_s w_s^{\text{ES}} = 1$).
    pub es_state_weights: Vec<T>,
    /// Trade-level Euler / component attributions. These are additive before
    /// rounding. Net figures retain small movements between offsetting trades
    /// even if the displayed allocations are too large to represent them.
    pub trade_attributions: Vec<MultiStateTradeAttribution<T>>,
}

/// Single-horizon portfolio report across all netting sets.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiStateHorizonReport<T: Real = f64> {
    pub n_states: usize,
    pub confidence: f64,
    pub state_labels: Vec<String>,
    pub netting_sets: BTreeMap<String, MultiStateNettingSetReport<T>>,
    pub total_initial_state_npv: T,
    pub total_expected_npv: T,
    pub total_expected_migration_adjustment: T,
    /// Sum of netting-set VaRs. Without a joint migration model this
    /// need not bound portfolio VaR.
    pub sum_netting_set_var: T,
    /// Conservative additive sum of netting-set migration ES across netting sets.
    pub sum_netting_set_expected_shortfall: T,
}

/// Multi-horizon portfolio cube storing trade state-contingent valuations (`[time_idx][trade_idx][state_idx]`).
#[derive(Clone, Debug, PartialEq)]
pub struct MultiStatePortfolioCube<T: Real = f64> {
    times: Vec<f64>,
    n_states: usize,
    state_labels: Vec<String>,
    horizon_trades: Vec<Vec<MultiStateTradeValuation<T>>>,
}

impl<T: Real> MultiStatePortfolioCube<T> {
    /// Constructs and validates a multi-horizon [`MultiStatePortfolioCube`].
    pub fn try_new(
        times: Vec<f64>,
        n_states: usize,
        state_labels: Option<Vec<String>>,
        horizon_trades: Vec<Vec<MultiStateTradeValuation<T>>>,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            if times.is_empty()
                || !times.iter().all(|t| t.is_finite() && *t >= 0.0)
                || !times.windows(2).all(|w| w[1] > w[0])
            {
                return Err(SmrcMultiStateError::InvalidInput(
                    "cube times must be non-empty, finite, non-negative, and strictly increasing"
                        .to_string(),
                ));
            }
            if n_states < 2 {
                return Err(SmrcMultiStateError::InvalidConfig(
                    "n_states must be at least 2 (non-default + absorbed default)".to_string(),
                ));
            }
            if horizon_trades.len() != times.len() {
                return Err(SmrcMultiStateError::InvalidInput(format!(
                    "horizon_trades length {} != times length {}",
                    horizon_trades.len(),
                    times.len()
                )));
            }
            let labels = resolve_state_labels(n_states, state_labels)?;
            for (k, trades) in horizon_trades.iter().enumerate() {
                for tr in trades {
                    validate_trade_shape(tr, n_states, k)?;
                }
            }
            Ok(Self {
                times,
                n_states,
                state_labels: labels,
                horizon_trades,
            })
        })
    }

    pub fn times(&self) -> &[f64] {
        &self.times
    }

    pub fn n_times(&self) -> usize {
        self.times.len()
    }

    pub fn n_states(&self) -> usize {
        self.n_states
    }

    pub fn state_labels(&self) -> &[String] {
        &self.state_labels
    }

    pub fn trades_at(&self, time_idx: usize) -> Option<&[MultiStateTradeValuation<T>]> {
        self.horizon_trades.get(time_idx).map(Vec::as_slice)
    }
}

/// Multi-horizon aggregation report produced from [`MultiStatePortfolioCube`].
#[derive(Clone, Debug, PartialEq)]
pub struct MultiStateCubeReport<T: Real = f64> {
    pub times: Vec<f64>,
    pub n_states: usize,
    pub confidence: f64,
    pub state_labels: Vec<String>,
    pub horizons: Vec<MultiStateHorizonReport<T>>,
    pub expected_migration_adjustment_profile: Vec<T>,
    pub sum_var_profile: Vec<T>,
    pub sum_expected_shortfall_profile: Vec<T>,
}

/// Multi-state credit-rating NPV & discrete migration risk aggregator.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiStateNpvAggregator<T: Real = f64> {
    n_states: usize,
    confidence: f64,
    state_labels: Vec<String>,
    default_csa: Option<MultiStateCsaSpec<T>>,
}

fn resolve_state_labels(n_states: usize, supplied: Option<Vec<String>>) -> Res<Vec<String>> {
    if let Some(labels) = supplied {
        if labels.len() != n_states {
            return Err(SmrcMultiStateError::InvalidConfig(format!(
                "state_labels length {} != n_states {}",
                labels.len(),
                n_states
            )));
        }
        return Ok(labels);
    }
    let mut labels = Vec::new();
    labels
        .try_reserve_exact(n_states)
        .map_err(|_| SmrcMultiStateError::InvalidConfig("state label capacity overflow".into()))?;
    for s in 0..(n_states - 1) {
        labels.push(format!("R{s}"));
    }
    labels.push("D".to_string());
    Ok(labels)
}

fn validate_trade_shape<T: Real>(
    tr: &MultiStateTradeValuation<T>,
    n_states: usize,
    horizon_idx: usize,
) -> Res<()> {
    let tid = tr.trade_id.trim();
    let nsid = tr.netting_set_id.trim();
    if tid.is_empty() || nsid.is_empty() {
        return Err(SmrcMultiStateError::InvalidInput(format!(
            "horizon {horizon_idx}: trade_id and netting_set_id must be non-empty"
        )));
    }
    if !tr.multiplier.all_lanes_finite() {
        return Err(SmrcMultiStateError::NonFiniteInput(format!(
            "trade '{tid}' multiplier"
        )));
    }
    if !tr.fx_to_base.all_lanes_finite() || tr.fx_to_base.val() <= 0.0 {
        return Err(SmrcMultiStateError::InvalidFxRate {
            ccy: format!("trade:{tid}"),
        });
    }
    if !tr.state_npvs.iter().all(Real::all_lanes_finite) {
        return Err(SmrcMultiStateError::NonFiniteInput(format!(
            "trade '{tid}' state_npvs"
        )));
    }
    if let Some(exposure) = tr.default_exposure_override {
        if !exposure.all_lanes_finite() {
            return Err(SmrcMultiStateError::NonFiniteInput(format!(
                "trade '{tid}' default_exposure_override"
            )));
        }
        if tr.recovery_rate.is_none() {
            return Err(SmrcMultiStateError::InvalidInput(format!(
                "trade '{tid}' default_exposure_override requires a recovery rate"
            )));
        }
    }
    match tr.recovery_rate {
        None => {
            if tr.state_npvs.len() != n_states {
                return Err(SmrcMultiStateError::InvalidInput(format!(
                    "trade '{tid}' expected {n_states} explicit state NPVs, got {}",
                    tr.state_npvs.len()
                )));
            }
        }
        Some(r) => {
            if tr.state_npvs.len() != n_states - 1 {
                return Err(SmrcMultiStateError::InvalidInput(format!(
                    "trade '{tid}' with recovery_rate expected {} non-default state NPVs, got {}",
                    n_states - 1,
                    tr.state_npvs.len()
                )));
            }
            if !r.all_lanes_finite() {
                return Err(SmrcMultiStateError::NonFiniteInput(format!(
                    "trade '{tid}' recovery_rate"
                )));
            }
            if !(0.0..=1.0).contains(&r.val()) {
                return Err(SmrcMultiStateError::InvalidInput(format!(
                    "trade '{tid}' recovery_rate must lie in [0, 1], got {}",
                    r.val()
                )));
            }
        }
    }
    Ok(())
}

fn extract_and_validate_probs<T: Real>(
    input: &MultiStateTransitionInput<T>,
    initial_state: usize,
    n_states: usize,
    ns_id: &str,
) -> Res<Vec<T>> {
    if initial_state >= n_states {
        return Err(SmrcMultiStateError::InvalidInput(format!(
            "netting set '{ns_id}' initial_state {initial_state} >= n_states {n_states}"
        )));
    }
    match input {
        MultiStateTransitionInput::ProbabilityVector(probs) => {
            validate_prob_row(probs, n_states, ns_id, initial_state)?;
            Ok(probs.clone())
        }
        MultiStateTransitionInput::TransitionMatrix(mat) => {
            if mat.len() != n_states {
                return Err(SmrcMultiStateError::InvalidProbabilities(format!(
                    "netting set '{ns_id}' transition matrix must be {n_states}x{n_states}"
                )));
            }
            for (r, row) in mat.iter().enumerate() {
                validate_prob_row(row, n_states, ns_id, r)?;
            }
            Ok(mat[initial_state].clone())
        }
    }
}

fn validate_prob_row<T: Real>(row: &[T], n_states: usize, label: &str, from: usize) -> Res<()> {
    if row.len() != n_states {
        return Err(SmrcMultiStateError::InvalidProbabilities(format!(
            "{label}[row {from}]: expected {n_states} probabilities, got {}",
            row.len()
        )));
    }
    let mut sum = 0.0;
    for (s, &p) in row.iter().enumerate() {
        if !p.all_lanes_finite() {
            return Err(SmrcMultiStateError::NonFiniteInput(format!(
                "{label}[row {from}] probability[{s}]"
            )));
        }
        if p.val() < 0.0 {
            return Err(SmrcMultiStateError::InvalidProbabilities(format!(
                "{label}[row {from}] probability[{s}] must be non-negative, got {}",
                p.val()
            )));
        }
        if from == n_states - 1 {
            let target = if s == from { 1.0 } else { 0.0 };
            if (p.val() - target).abs() > 1e-10 {
                return Err(SmrcMultiStateError::InvalidProbabilities(format!(
                    "netting set '{label}' final transition row must be absorbing Default"
                )));
            }
        }
        sum += p.val();
    }
    if (sum - 1.0).abs() > 1e-10 {
        return Err(SmrcMultiStateError::InvalidProbabilities(format!(
            "{label}[row {from}]: probabilities must sum to 1, got {sum:.12}"
        )));
    }
    Ok(())
}

/// Computes exact discrete VaR, ES, and state weights for losses `losses[0..K]`
/// with probabilities `probs[0..K]` ($\sum_s p_s = 1$) at confidence $\alpha \in (0, 1)$.
///
/// Ties at the VaR quantile level split boundary mass proportionally to state probabilities,
/// preserving exact permutation symmetry and exact Euler additivity $\sum_i \mathrm{ES}_i = \mathrm{ES}_\alpha$.
fn discrete_var_es_and_weights<T: Real>(
    losses: &[T],
    probs: &[T],
    alpha: f64,
) -> (T, T, Vec<T>, Vec<T>) {
    let k = losses.len();
    let mut ord: Vec<usize> = (0..k).collect();
    ord.sort_unstable_by(|&a, &b| losses[a].val().total_cmp(&losses[b].val()).then(a.cmp(&b)));

    // Compare signed distances. Rounding F(x) to alpha first can select
    // the wrong loss when the next atom is smaller than one ulp of alpha.
    let mut distance = OrderedSum::default();
    distance.add(-alpha);
    let mut quantile = 0;
    for (m, &s) in ord.iter().enumerate() {
        if probs[s].val() > 0.0 {
            quantile = m;
            distance.add(probs[s].val());
            if distance.value() >= 0. {
                break;
            }
        }
    }

    let tie_block = |pivot: usize| {
        let loss = losses[ord[pivot]].val();
        let start = ord.partition_point(|&s| losses[s].val() < loss);
        let end = ord.partition_point(|&s| losses[s].val() <= loss);
        start..end
    };
    let split_mass = |weights: &mut [T], block: &[usize], mass: T| {
        let mut positive = block.iter().copied().filter(|&s| probs[s].val() > 0.0);
        let first = positive.next().expect("positive probability at boundary");
        if positive.clone().next().is_none() {
            weights[first] = mass;
        } else {
            let mut total = OrderedRiskSum::default();
            total.add(probs[first]);
            for s in positive {
                total.add(probs[s]);
            }
            let sum = total.value();
            for &s in block {
                if probs[s].val() > 0.0 {
                    weights[s] = mass * (probs[s] / sum);
                }
            }
        }
    };
    let mut var_weights = vec![T::zero(); k];
    let var_block = tie_block(quantile);
    split_mass(&mut var_weights, &ord[var_block.clone()], T::one());

    // Fill ES from the worst losses down. At an exact boundary the lowest
    // included loss absorbs the residual, preserving the right derivative.
    let mut es_weights = vec![T::zero(); k];
    let tail = 1. - alpha;
    let mut distance = OrderedSum::default();
    distance.add(-tail);
    let mut cutoff = var_block;
    for m in (cutoff.end..k).rev() {
        distance.add(probs[ord[m]].val());
        if distance.value() >= 0. {
            cutoff = tie_block(m);
            break;
        }
    }
    let mut remaining = OrderedRiskSum::default();
    remaining.add(T::from_f64(tail));
    for &s in &ord[cutoff.end..] {
        es_weights[s] = probs[s] / tail;
        remaining.add(-probs[s]);
    }
    split_mass(&mut es_weights, &ord[cutoff], remaining.value() / tail);

    let var = dot(&var_weights, losses);
    let es = dot(&es_weights, losses);
    (var, es, var_weights, es_weights)
}

impl<T: Real> MultiStateNpvAggregator<T> {
    /// Constructs and validates a [`MultiStateNpvAggregator`].
    pub fn try_new(
        n_states: usize,
        confidence: f64,
        state_labels: Option<Vec<String>>,
        default_csa: Option<MultiStateCsaSpec<T>>,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            if n_states < 2 {
                return Err(SmrcMultiStateError::InvalidConfig(
                    "n_states must be at least 2 (non-default states + absorbed default)"
                        .to_string(),
                ));
            }
            if !confidence.is_finite() || !(0.0 < confidence && confidence < 1.0) {
                return Err(SmrcMultiStateError::InvalidConfig(
                    "confidence must be finite and lie strictly in (0, 1)".to_string(),
                ));
            }
            let labels = resolve_state_labels(n_states, state_labels)?;
            if let Some(ref csa) = default_csa {
                csa.validate("default_csa")?;
            }
            Ok(Self {
                n_states,
                confidence,
                state_labels: labels,
                default_csa,
            })
        })
    }

    pub fn n_states(&self) -> usize {
        self.n_states
    }

    pub fn confidence(&self) -> f64 {
        self.confidence
    }

    pub fn state_labels(&self) -> &[String] {
        &self.state_labels
    }

    /// Aggregates a single-horizon snapshot of multi-state trade valuations into
    /// per-netting-set state NPVs, migration P&L, expected migration valuation adjustment,
    /// exact discrete migration VaR / ES, and trade Euler / component attributions.
    pub fn try_aggregate_snapshot(
        &self,
        trades: &[MultiStateTradeValuation<T>],
        netting_set_configs: &BTreeMap<String, MultiStateNettingSetConfig<T>>,
    ) -> Res<MultiStateHorizonReport<T>> {
        TapeScope::rollback_on_err(|| {
            for trade in trades {
                validate_trade_shape(trade, self.n_states, 0)?;
            }
            self.aggregate_snapshot_inner(trades, netting_set_configs, &self.state_labels)
        })
    }

    /// Aggregates a full multi-horizon [`MultiStatePortfolioCube`] across all dates.
    pub fn try_aggregate_cube(
        &self,
        cube: &MultiStatePortfolioCube<T>,
        horizon_configs: &[BTreeMap<String, MultiStateNettingSetConfig<T>>],
    ) -> Res<MultiStateCubeReport<T>> {
        TapeScope::rollback_on_err(|| {
            if cube.n_states() != self.n_states {
                return Err(SmrcMultiStateError::InvalidInput(format!(
                    "cube n_states {} != aggregator n_states {}",
                    cube.n_states(),
                    self.n_states
                )));
            }
            if horizon_configs.len() != cube.n_times() {
                return Err(SmrcMultiStateError::InvalidInput(format!(
                    "horizon_configs length {} != cube n_times {}",
                    horizon_configs.len(),
                    cube.n_times()
                )));
            }
            let mut horizons = Vec::with_capacity(cube.n_times());
            let mut emva_profile = Vec::with_capacity(cube.n_times());
            let mut var_profile = Vec::with_capacity(cube.n_times());
            let mut es_profile = Vec::with_capacity(cube.n_times());

            for (k, cfg_map) in horizon_configs.iter().enumerate() {
                let trades = cube.trades_at(k).expect("validated horizon index");
                let hrep = self.aggregate_snapshot_inner(trades, cfg_map, cube.state_labels())?;
                emva_profile.push(hrep.total_expected_migration_adjustment);
                var_profile.push(hrep.sum_netting_set_var);
                es_profile.push(hrep.sum_netting_set_expected_shortfall);
                horizons.push(hrep);
            }

            Ok(MultiStateCubeReport {
                times: cube.times().to_vec(),
                n_states: self.n_states,
                confidence: self.confidence,
                state_labels: cube.state_labels().to_vec(),
                horizons,
                expected_migration_adjustment_profile: emva_profile,
                sum_var_profile: var_profile,
                sum_expected_shortfall_profile: es_profile,
            })
        })
    }

    // Trade shapes have been validated by the snapshot entry point or cube constructor.
    fn aggregate_snapshot_inner(
        &self,
        trades: &[MultiStateTradeValuation<T>],
        netting_set_configs: &BTreeMap<String, MultiStateNettingSetConfig<T>>,
        state_labels: &[String],
    ) -> Res<MultiStateHorizonReport<T>> {
        let k_states = self.n_states;
        let def_state = k_states - 1;

        let mut grouped: BTreeMap<&str, Vec<&MultiStateTradeValuation<T>>> = BTreeMap::new();
        for tr in trades {
            grouped
                .entry(tr.netting_set_id.trim())
                .or_default()
                .push(tr);
        }

        let mut netting_sets = BTreeMap::new();
        let mut total_initial_state_npv = OrderedRiskSum::default();
        let mut total_expected_npv = OrderedRiskSum::default();
        let mut total_expected_migration_adjustment = OrderedRiskSum::default();
        let mut sum_netting_set_var = OrderedRiskSum::default();
        let mut sum_netting_set_expected_shortfall = OrderedRiskSum::default();

        for (ns_id, ns_trades) in grouped {
            let cfg = netting_set_configs.get(ns_id).ok_or_else(|| {
                SmrcMultiStateError::InvalidInput(format!(
                    "missing MultiStateNettingSetConfig for netting set '{ns_id}'"
                ))
            })?;
            let probs =
                extract_and_validate_probs(&cfg.transition, cfg.initial_state, k_states, ns_id)?;
            let csa_opt = cfg.csa.as_ref().or(self.default_csa.as_ref());
            if let Some(csa) = csa_opt {
                csa.validate(&format!("netting_set:{ns_id}.csa"))?;
            }

            let s0 = cfg.initial_state;
            let s_ref = if s0 < def_state { s0 } else { def_state - 1 };

            let has_recovery_trade = ns_trades.iter().any(|tr| tr.recovery_rate.is_some());
            let exposure = |tr: &MultiStateTradeValuation<T>| {
                tr.default_exposure_override.unwrap_or(tr.state_npvs[s_ref])
            };

            // Net original-currency marks and movements before rounding
            // converted amounts. A hedge can be smaller than one unit in
            // the last place of either leg, including in its FX sensitivity.
            let mut raw_ns_states = Vec::with_capacity(k_states);
            let mut migration_pnl_by_state = vec![T::zero(); k_states];
            let initial_terms: Vec<_> = ns_trades
                .iter()
                .map(|tr| tr.cash(tr.state_npvs[s_ref]))
                .collect();
            let negative_initial = || initial_terms.iter().map(|&(w, x)| (-w, x));
            let mut terms = Vec::with_capacity(ns_trades.len());
            for (s, pnl) in migration_pnl_by_state.iter_mut().enumerate() {
                terms.clear();
                terms.extend(ns_trades.iter().map(|tr| {
                    let mark = if s == def_state && has_recovery_trade {
                        exposure(tr)
                    } else {
                        tr.state_npvs[s]
                    };
                    tr.cash(mark)
                }));
                raw_ns_states.push(T::sum_products(&terms));
                if s != s_ref && s != def_state {
                    terms.extend(negative_initial());
                    *pnl = T::sum_products(&terms);
                }
            }

            // The final state is the close-out before any recovery losses.
            let mut default_terms = terms;
            struct TradeNettingData<'a, T: Real> {
                trade: &'a MultiStateTradeValuation<T>,
                closeout_exposure: T,
                explicit_default: Option<T>,
            }
            let trade_data: Vec<_> = ns_trades
                .into_iter()
                .map(|tr| TradeNettingData {
                    trade: tr,
                    closeout_exposure: tr.in_base(exposure(tr)),
                    explicit_default: tr.state_npvs.get(def_state).map(|&v| tr.in_base(v)),
                })
                .collect();

            // Net before applying recovery and collateral to the close-out.
            let (collateral_held, uncoll_ratio, eff_ns_def, trade_eff_defs) = if !has_recovery_trade
            {
                let pre_def_val = raw_ns_states[s0];
                let scale_explicit = csa_opt.is_some() && pre_def_val.val() > 0.;
                let initial = if s0 == def_state {
                    &default_terms[..]
                } else {
                    &initial_terms[..]
                };
                let (c0, unsecured, ratio, _) = match csa_opt {
                    None => (T::zero(), T::zero(), T::one(), Vec::new()),
                    Some(csa) => csa.collateral(initial, initial, pre_def_val),
                };
                // V = D + C*(V0−D)/E. Keep both signed collateral
                // and the explicit payoff when U/E rounds to one.
                let closeout = |initial, default| {
                    if !scale_explicit {
                        return default;
                    }
                    if unsecured.val() <= 0. {
                        return initial;
                    }
                    let unit = Wide::from_f64(1.) / pre_def_val.val();
                    let amount = T::sum_products(&[
                        (unit, [default, pre_def_val]),
                        (unit, [initial, c0]),
                        (-unit, [default, c0]),
                    ]);
                    amount / (pre_def_val / pre_def_val.val())
                };
                let eff_def = closeout(pre_def_val, raw_ns_states[def_state]);
                let factor = if scale_explicit { ratio } else { T::one() };
                let defs = trade_data
                    .iter()
                    .map(|td| {
                        let tr = td.trade;
                        let default = td.explicit_default.unwrap();
                        let initial = if s0 == def_state {
                            default
                        } else {
                            td.closeout_exposure
                        };
                        (
                            closeout(initial, default),
                            tr.movement(tr.state_npvs[def_state], tr.state_npvs[s0]) * factor,
                        )
                    })
                    .collect();
                default_terms.extend(negative_initial());
                migration_pnl_by_state[def_state] = T::sum_products(&default_terms) * factor;
                (c0, ratio, eff_def, defs)
            } else {
                let e_ns = raw_ns_states[def_state];

                // A common cash unit cancels out of all shares. Normalize
                // before accumulating gross exposures, which can overflow
                // even when the net exposure and every payment are finite.
                let unit = trade_data
                    .iter()
                    .map(|td| td.closeout_exposure.val().abs())
                    .fold(f64::MIN_POSITIVE, f64::max);
                let mut recoveries = Vec::with_capacity(trade_data.len());
                let mut weights = OrderedRiskSum::default();
                let mut payments = OrderedRiskSum::default();
                let mut losses = OrderedRiskSum::default();
                let mut rates = OrderedRiskSum::default();
                let mut rec_count = 0usize;

                for td in &trade_data {
                    let e = td.closeout_exposure;
                    let (w, wr, loss) = match td.trade.recovery_rate {
                        Some(rec) => {
                            let w = e.abs() / unit;
                            rates.add(rec);
                            rec_count += 1;
                            (w, w * rec, w * (T::one() - rec))
                        }
                        None if e.val() > 0. => {
                            let w = e / unit;
                            let wr = td.explicit_default.unwrap() / unit;
                            (w, wr, w - wr)
                        }
                        None => (T::zero(), T::zero(), T::zero()),
                    };
                    weights.add(w);
                    payments.add(wr);
                    losses.add(loss);
                    recoveries.push((w, wr, loss));
                }

                // Retain both R and LGD even near zero or full recovery.
                let w_ns = weights.value();
                let (recovery, lgd) = if w_ns.val() > 0.0 {
                    (payments.value() / w_ns, losses.value() / w_ns)
                } else {
                    let r = rates.value() / rec_count as f64;
                    (r, T::one() - r)
                };

                let settle = |collateral: &[ConvertedMark<T>], unsecured: T| {
                    let (payment, loss) = if unsecured.val() > 0. {
                        (recovery, lgd)
                    } else {
                        (T::one(), T::zero())
                    };
                    settle_cash(
                        &initial_terms,
                        &default_terms,
                        collateral,
                        payment,
                        loss,
                        T::zero(),
                    )
                };
                let uncollateralized = settle(&[], pos_part_ad(e_ns));
                raw_ns_states[def_state] = uncollateralized.0;
                let (c0, unsecured, ratio, (eff_def, movement)) = match csa_opt {
                    None => (T::zero(), pos_part_ad(e_ns), T::one(), uncollateralized),
                    Some(csa) => {
                        let absorbed = [base_cash(raw_ns_states[s0])];
                        let initial = if s0 == def_state {
                            &absorbed[..]
                        } else {
                            &initial_terms[..]
                        };
                        let (c0, unsecured, ratio, collateral) =
                            csa.collateral(initial, &default_terms, e_ns);
                        (c0, unsecured, ratio, settle(&collateral, unsecured))
                    }
                };
                migration_pnl_by_state[def_state] = movement;

                // Allocate net closeout plus each trade's deviation from
                // the weighted recovery. A flat or negative book can lose
                // excess posted collateral without a meaningful U/E ratio.
                let mut defs = Vec::with_capacity(trade_data.len());
                for (td, (w, wr, loss)) in trade_data.iter().zip(recoveries) {
                    let tr = td.trade;
                    let (payment_fraction, loss_fraction, adjustment) =
                        if e_ns.val() > 0. && unsecured.val() > 0. {
                            let deviation = unsecured * ((wr - w * recovery) / w_ns);
                            let paid = if csa_opt.is_none() {
                                recovery
                            } else {
                                eff_def / e_ns
                            };
                            (paid, ratio * lgd, deviation)
                        } else {
                            let share = if w_ns.val() > 0. {
                                loss / w_ns
                            } else if let Some(rec) = td.trade.recovery_rate {
                                (T::one() - rec) / rec_count as f64
                            } else {
                                T::zero()
                            };
                            (T::one(), T::zero(), -unsecured * share)
                        };
                    defs.push(settle_cash(
                        &[tr.cash(tr.state_npvs[s_ref])],
                        &[tr.cash(exposure(tr))],
                        &[],
                        payment_fraction,
                        loss_fraction,
                        adjustment,
                    ));
                }
                (c0, ratio, eff_def, defs)
            };

            let mut eff_ns_states = raw_ns_states.clone();
            eff_ns_states[def_state] = eff_ns_def;

            let initial_state_npv = eff_ns_states[s0];
            if s0 == def_state {
                for (pnl, v) in migration_pnl_by_state.iter_mut().zip(&eff_ns_states) {
                    *pnl = *v - initial_state_npv;
                }
            }
            let migration_loss_by_state: Vec<_> =
                migration_pnl_by_state.iter().map(|&v| -v).collect();
            let expected_npv = dot(&probs, &eff_ns_states);
            let expected_migration_adjustment = dot(&probs, &migration_pnl_by_state);

            if ![collateral_held, uncoll_ratio, expected_npv]
                .iter()
                .all(Real::all_lanes_finite)
                || !raw_ns_states
                    .iter()
                    .chain(&migration_loss_by_state)
                    .all(Real::all_lanes_finite)
            {
                return Err(SmrcMultiStateError::NonFiniteInput(format!(
                    "netting set '{ns_id}' migration losses"
                )));
            }
            let (migration_var, migration_expected_shortfall, var_weights, es_state_weights) =
                discrete_var_es_and_weights(&migration_loss_by_state, &probs, self.confidence);

            // Attribute each trade using the same state weights.
            let mut trade_attributions = Vec::with_capacity(trade_data.len());
            for (td, (value, adjustment)) in trade_data.into_iter().zip(trade_eff_defs) {
                let tr = td.trade;
                let trade_id = tr.trade_id.trim().to_string();
                let mut eff_trade = Vec::with_capacity(k_states);
                let mut t_pnl = Vec::with_capacity(k_states);
                for (s, &mark) in tr.state_npvs[..def_state].iter().enumerate() {
                    let v = tr.in_base(mark);
                    eff_trade.push(v);
                    t_pnl.push(if s == s0 {
                        T::zero()
                    } else if s0 == def_state {
                        v - value
                    } else {
                        tr.movement(mark, tr.state_npvs[s0])
                    });
                }
                eff_trade.push(value);
                t_pnl.push(if s0 == def_state {
                    T::zero()
                } else {
                    adjustment
                });
                let t_emva = dot(&probs, &t_pnl);
                let t_var = -dot(&var_weights, &t_pnl);
                let t_es = -dot(&es_state_weights, &t_pnl);
                if ![t_emva, t_var, t_es]
                    .iter()
                    .chain(&eff_trade)
                    .chain(&t_pnl)
                    .all(Real::all_lanes_finite)
                {
                    return Err(SmrcMultiStateError::NonFiniteInput(format!(
                        "trade '{trade_id}' migration attribution"
                    )));
                }
                trade_attributions.push(MultiStateTradeAttribution {
                    trade_id,
                    effective_state_npvs: eff_trade,
                    migration_pnl_by_state: t_pnl,
                    expected_migration_adjustment: t_emva,
                    var_attribution: t_var,
                    expected_shortfall_attribution: t_es,
                });
            }

            if !expected_migration_adjustment.all_lanes_finite()
                || !migration_var.all_lanes_finite()
                || !migration_expected_shortfall.all_lanes_finite()
            {
                return Err(SmrcMultiStateError::NonFiniteInput(format!(
                    "netting set '{ns_id}' migration output"
                )));
            }

            total_initial_state_npv.add(initial_state_npv);
            total_expected_npv.add(expected_npv);
            total_expected_migration_adjustment.add(expected_migration_adjustment);
            sum_netting_set_var.add(migration_var);
            sum_netting_set_expected_shortfall.add(migration_expected_shortfall);

            netting_sets.insert(
                ns_id.to_string(),
                MultiStateNettingSetReport {
                    netting_set_id: ns_id.to_string(),
                    initial_state: s0,
                    transition_probabilities: probs,
                    raw_state_npvs: raw_ns_states,
                    state_npvs: eff_ns_states,
                    collateral_held,
                    uncollateralized_default_ratio: uncoll_ratio,
                    migration_pnl_by_state,
                    migration_loss_by_state,
                    initial_state_npv,
                    expected_npv,
                    expected_migration_adjustment,
                    migration_var,
                    migration_expected_shortfall,
                    es_state_weights,
                    trade_attributions,
                },
            );
        }

        let total_initial_state_npv = total_initial_state_npv.value();
        let total_expected_npv = total_expected_npv.value();
        let total_expected_migration_adjustment = total_expected_migration_adjustment.value();
        let sum_netting_set_var = sum_netting_set_var.value();
        let sum_netting_set_expected_shortfall = sum_netting_set_expected_shortfall.value();
        if ![
            total_initial_state_npv,
            total_expected_npv,
            total_expected_migration_adjustment,
            sum_netting_set_var,
            sum_netting_set_expected_shortfall,
        ]
        .iter()
        .all(Real::all_lanes_finite)
        {
            return Err(SmrcMultiStateError::NonFiniteInput(
                "portfolio migration totals".into(),
            ));
        }
        Ok(MultiStateHorizonReport {
            n_states: k_states,
            confidence: self.confidence,
            state_labels: state_labels.to_vec(),
            netting_sets,
            total_initial_state_npv,
            total_expected_npv,
            total_expected_migration_adjustment,
            sum_netting_set_var,
            sum_netting_set_expected_shortfall,
        })
    }
}
