//! Checked cross-currency quote pullbacks.
//!
//! The CNY/CNH distinction is deliberately kept local to this additive API;
//! the legacy `ccb::Currency` enum predates CNH and is therefore not widened.
//! Quotes are domestic-per-foreign and the basis is added to the domestic
//! minus foreign continuously compounded rate.

use ql_ad::{Dual2, Real};
use ql_time::Date;
use std::collections::BTreeMap;
use thiserror::Error;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum XcyCurrencyV15 {
    Cny,
    Cnh,
    Hkd,
    Usd,
    Eur,
    Other(String),
}

impl XcyCurrencyV15 {
    pub fn code(&self) -> &str {
        match self {
            Self::Cny => "CNY",
            Self::Cnh => "CNH",
            Self::Hkd => "HKD",
            Self::Usd => "USD",
            Self::Eur => "EUR",
            Self::Other(code) => code.as_str(),
        }
    }

    pub fn try_from_code(code: &str) -> Result<Self, XcyCurveQuoteErrorV15> {
        let normalized = code.trim().to_ascii_uppercase();
        if normalized.is_empty() {
            return Err(XcyCurveQuoteErrorV15::InvalidInput(
                "currency code is empty".into(),
            ));
        }
        Ok(match normalized.as_str() {
            "CNY" => Self::Cny,
            "CNH" => Self::Cnh,
            "HKD" => Self::Hkd,
            "USD" => Self::Usd,
            "EUR" => Self::Eur,
            _ => Self::Other(normalized),
        })
    }
}

impl TryFrom<&ccb::Currency> for XcyCurrencyV15 {
    type Error = XcyCurveQuoteErrorV15;

    fn try_from(currency: &ccb::Currency) -> Result<Self, Self::Error> {
        match currency {
            ccb::Currency::Cny => Ok(Self::Cny),
            ccb::Currency::Hkd => Ok(Self::Hkd),
            ccb::Currency::Usd => Ok(Self::Usd),
            ccb::Currency::Other(code) => Self::try_from_code(code),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XcyQuoteKindV15 {
    OnshoreCnyOis,
    OnshoreCnyIrs,
    OffshoreCnhOis,
    OffshoreHkdOis,
    OffshoreUsdOis,
    OffshoreCnhIrs,
    OffshoreHkdIrs,
    OffshoreUsdIrs,
    FxForward,
    CrossCurrencyBasis,
    ParCds,
}

#[derive(Clone, Debug, PartialEq)]
pub struct XcyCurveQuoteSlotV15 {
    pub id: String,
    pub kind: XcyQuoteKindV15,
    pub domestic: XcyCurrencyV15,
    pub foreign: Option<XcyCurrencyV15>,
    pub curve_index: usize,
    pub pillar: usize,
    pub pillar_date: Date,
    pub terminal_date: Date,
    pub cash_settlement: Date,
    pub buyer: Option<bool>,
    pub quote_unit: f64,
}

impl XcyCurveQuoteSlotV15 {
    pub fn new(
        id: impl Into<String>,
        kind: XcyQuoteKindV15,
        domestic: XcyCurrencyV15,
        curve_index: usize,
        pillar: usize,
        pillar_date: Date,
        quote_unit: f64,
    ) -> Self {
        Self {
            id: id.into(),
            kind,
            domestic,
            foreign: None,
            curve_index,
            pillar,
            pillar_date,
            terminal_date: pillar_date,
            cash_settlement: pillar_date,
            buyer: None,
            quote_unit,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct XcyCurveQuoteSpecV15 {
    pub as_of: Date,
    pub slots: Vec<XcyCurveQuoteSlotV15>,
}

impl XcyCurveQuoteSpecV15 {
    pub fn new(as_of: Date, slots: Vec<XcyCurveQuoteSlotV15>) -> Self {
        Self { as_of, slots }
    }
}

#[derive(Clone, Debug, Error, PartialEq)]
pub enum XcyCurveQuoteErrorV15 {
    #[error("invalid cross-currency quote input: {0}")]
    InvalidInput(String),
    #[error("cross-currency quote identifiers are duplicated")]
    DuplicateIdentifier,
    #[error("cross-currency dependency order is not triangular")]
    InvalidTriangularOrder,
    #[error("cross-currency parity residual is not finite")]
    NonFiniteParity,
    #[error("cross-currency parity exponent is outside the checked range")]
    ExponentOverflow,
}

#[derive(Clone, Debug, PartialEq)]
pub struct XcyCurveQuotePullbackV15<const Q: usize> {
    pub spec: XcyCurveQuoteSpecV15,
    pub quote_values: [f64; Q],
    pub quote_units: Vec<f64>,
    pub pillar_jets: Vec<Dual2<Q>>,
    pub max_scaled_solve_residual: f64,
    pub scaled_condition: f64,
    pub parity_residual: f64,
    pub hessian_symmetric: bool,
}

fn validate_slot_order(
    spec: &XcyCurveQuoteSpecV15,
    quotes_len: usize,
) -> Result<(), XcyCurveQuoteErrorV15> {
    if spec.slots.is_empty() || quotes_len != spec.slots.len() {
        return Err(XcyCurveQuoteErrorV15::InvalidInput(
            "quote/slot cardinality mismatch".into(),
        ));
    }
    let mut ids = std::collections::BTreeSet::new();
    let mut curves: BTreeMap<(XcyCurrencyV15, usize), (usize, Date)> = BTreeMap::new();
    let mut previous_global: Option<(XcyCurrencyV15, usize, usize, Date)> = None;
    for slot in &spec.slots {
        if slot.id.trim().is_empty() || !ids.insert(slot.id.clone()) {
            return Err(XcyCurveQuoteErrorV15::DuplicateIdentifier);
        }
        if slot.domestic.code().is_empty()
            || !slot.quote_unit.is_finite()
            || slot.quote_unit <= 0.0
            || slot.pillar_date < spec.as_of
            || (slot.pillar_date == spec.as_of && !matches!(slot.kind, XcyQuoteKindV15::FxForward))
            || slot.terminal_date < spec.as_of
            || slot.cash_settlement < spec.as_of
        {
            return Err(XcyCurveQuoteErrorV15::InvalidInput(
                "invalid currency, unit or helper date".into(),
            ));
        }
        if matches!(
            slot.kind,
            XcyQuoteKindV15::FxForward | XcyQuoteKindV15::CrossCurrencyBasis
        ) && slot.foreign.is_none()
        {
            return Err(XcyCurveQuoteErrorV15::InvalidInput(
                "FX/basis quote requires a foreign currency".into(),
            ));
        }
        if let Some(foreign) = &slot.foreign
            && foreign == &slot.domestic
        {
            return Err(XcyCurveQuoteErrorV15::InvalidInput(
                "domestic and foreign currencies must differ".into(),
            ));
        }
        if let Some((previous_domestic, curve, pillar, date)) = previous_global
            && previous_domestic == slot.domestic
            && (slot.curve_index < curve
                || (slot.curve_index == curve
                    && (slot.pillar < pillar
                        || (slot.pillar == pillar && slot.pillar_date <= date))))
        {
            return Err(XcyCurveQuoteErrorV15::InvalidTriangularOrder);
        }
        let key = (slot.domestic.clone(), slot.curve_index);
        if let Some((pillar, date)) = curves.get(&key)
            && (slot.pillar < *pillar || (slot.pillar == *pillar && slot.pillar_date <= *date))
        {
            return Err(XcyCurveQuoteErrorV15::InvalidTriangularOrder);
        }
        curves.insert(key, (slot.pillar, slot.pillar_date));
        previous_global = Some((
            slot.domestic.clone(),
            slot.curve_index,
            slot.pillar,
            slot.pillar_date,
        ));
    }
    Ok(())
}

/// Domestic-per-foreign forward under the fixed sign convention
/// `F = S * DF_foreign / DF_domestic * exp(basis * t)`.
pub fn cross_currency_forward_v15(
    spot_domestic_per_foreign: f64,
    domestic_discount: f64,
    foreign_discount: f64,
    basis: f64,
    time_years: f64,
) -> Result<f64, XcyCurveQuoteErrorV15> {
    if ![
        spot_domestic_per_foreign,
        domestic_discount,
        foreign_discount,
        basis,
        time_years,
    ]
    .iter()
    .all(|x| x.is_finite())
        || spot_domestic_per_foreign <= 0.0
        || domestic_discount <= 0.0
        || foreign_discount <= 0.0
        || time_years < 0.0
    {
        return Err(XcyCurveQuoteErrorV15::InvalidInput(
            "non-positive spot/discount or invalid time".into(),
        ));
    }
    let exponent = basis * time_years;
    if !exponent.is_finite() || exponent > 709.0 || exponent < -745.0 {
        return Err(XcyCurveQuoteErrorV15::ExponentOverflow);
    }
    let forward = spot_domestic_per_foreign * foreign_discount / domestic_discount * exponent.exp();
    forward
        .is_finite()
        .then_some(forward)
        .ok_or(XcyCurveQuoteErrorV15::NonFiniteParity)
}

pub fn verify_cross_currency_parity_v15(
    forward: f64,
    spot_domestic_per_foreign: f64,
    domestic_discount: f64,
    foreign_discount: f64,
    basis: f64,
    time_years: f64,
) -> Result<f64, XcyCurveQuoteErrorV15> {
    let expected = cross_currency_forward_v15(
        spot_domestic_per_foreign,
        domestic_discount,
        foreign_discount,
        basis,
        time_years,
    )?;
    let residual = forward - expected;
    residual
        .is_finite()
        .then_some(residual)
        .ok_or(XcyCurveQuoteErrorV15::NonFiniteParity)
}

pub fn cross_currency_forward_from_rates_v15(
    spot_domestic_per_foreign: f64,
    domestic_rate: f64,
    foreign_rate: f64,
    basis: f64,
    time_years: f64,
) -> Result<f64, XcyCurveQuoteErrorV15> {
    if ![
        spot_domestic_per_foreign,
        domestic_rate,
        foreign_rate,
        basis,
        time_years,
    ]
    .iter()
    .all(|x| x.is_finite())
        || spot_domestic_per_foreign <= 0.0
        || time_years < 0.0
    {
        return Err(XcyCurveQuoteErrorV15::InvalidInput(
            "invalid rate-parity input".into(),
        ));
    }
    let exponent = (domestic_rate - foreign_rate + basis) * time_years;
    if !exponent.is_finite() || exponent > 709.0 || exponent < -745.0 {
        return Err(XcyCurveQuoteErrorV15::ExponentOverflow);
    }
    let value = spot_domestic_per_foreign * exponent.exp();
    value
        .is_finite()
        .then_some(value)
        .ok_or(XcyCurveQuoteErrorV15::NonFiniteParity)
}

pub fn cross_currency_forward_dual2_v15<const Q: usize>(
    spot_domestic_per_foreign: Dual2<Q>,
    domestic_discount: Dual2<Q>,
    foreign_discount: Dual2<Q>,
    basis: Dual2<Q>,
    time_years: f64,
) -> Result<Dual2<Q>, XcyCurveQuoteErrorV15> {
    if !time_years.is_finite()
        || time_years < 0.0
        || !spot_domestic_per_foreign.all_lanes_finite()
        || !domestic_discount.all_lanes_finite()
        || !foreign_discount.all_lanes_finite()
        || !basis.all_lanes_finite()
        || spot_domestic_per_foreign.val <= 0.0
        || domestic_discount.val <= 0.0
        || foreign_discount.val <= 0.0
    {
        return Err(XcyCurveQuoteErrorV15::InvalidInput(
            "invalid AD parity input".into(),
        ));
    }
    let exponent = basis * time_years;
    if !exponent.val.is_finite() || exponent.val > 709.0 || exponent.val < -745.0 {
        return Err(XcyCurveQuoteErrorV15::ExponentOverflow);
    }
    let value = spot_domestic_per_foreign * foreign_discount / domestic_discount * exponent.exp();
    value
        .all_lanes_finite()
        .then_some(value)
        .ok_or(XcyCurveQuoteErrorV15::NonFiniteParity)
}

#[derive(Clone)]
struct CurvePillar<const Q: usize> {
    currency: XcyCurrencyV15,
    curve_index: usize,
    date: Date,
    t: f64,
    jet: Dual2<Q>,
}

#[derive(Clone)]
struct HazardPillar<const Q: usize> {
    currency: XcyCurrencyV15,
    curve_index: usize,
    date: Date,
    t: f64,
    jet: Dual2<Q>,
}

#[derive(Clone)]
struct FxPillar<const Q: usize> {
    domestic: XcyCurrencyV15,
    foreign: XcyCurrencyV15,
    date: Date,
    jet: Dual2<Q>,
}

#[derive(Clone)]
struct BasisPillar<const Q: usize> {
    domestic: XcyCurrencyV15,
    foreign: XcyCurrencyV15,
    date: Date,
    t: f64,
    jet: Dual2<Q>,
}

fn year_fraction(as_of: Date, date: Date) -> Result<f64, XcyCurveQuoteErrorV15> {
    let days = i64::from(date.days()) - i64::from(as_of.days());
    let t = days as f64 / 365.0;
    if !t.is_finite() || t <= 0.0 {
        Err(XcyCurveQuoteErrorV15::InvalidInput(
            "non-positive Act/365F pillar time".into(),
        ))
    } else {
        Ok(t)
    }
}

fn solve_implicit_jet<const Q: usize>(
    mut root: f64,
    derivative: &dyn Fn(f64) -> f64,
    residual: &dyn Fn(Dual2<Q>) -> Dual2<Q>,
) -> Result<Dual2<Q>, XcyCurveQuoteErrorV15> {
    for _ in 0..2 {
        let f_x = derivative(root);
        if !root.is_finite() || !f_x.is_finite() || f_x == 0.0 {
            return Err(XcyCurveQuoteErrorV15::InvalidInput(
                "singular nonlinear quote pillar".into(),
            ));
        }
        root -= residual(Dual2::from_value(root)).val / f_x;
    }
    let f_x = derivative(root);
    let r0 = residual(Dual2::from_value(root));
    if !root.is_finite()
        || !f_x.is_finite()
        || f_x == 0.0
        || !r0.all_lanes_finite()
        || r0.val.abs() > 1e-15 * (1.0 + (root * f_x).abs())
    {
        return Err(XcyCurveQuoteErrorV15::NonFiniteParity);
    }
    // First lift only the gradient. The second residual then contains exactly
    // F_qq + F_xq x_q + x_q F_qx + F_xx x_q x_q^T, without an F_x x_qq term.
    let mut jet = Dual2::from_value(root);
    jet.d1 = r0.d1.map(|d| -d / f_x);
    let r1 = residual(jet);
    for i in 0..Q {
        for j in 0..=i {
            let d2 = 0.5 * (-r1.d2[i][j] / f_x - r1.d2[j][i] / f_x);
            jet.d2[i][j] = d2;
            jet.d2[j][i] = d2;
        }
    }
    if !jet.all_lanes_finite() {
        Err(XcyCurveQuoteErrorV15::NonFiniteParity)
    } else {
        Ok(jet)
    }
}

fn curve_prefix<const Q: usize>(
    pillars: &[CurvePillar<Q>],
    domestic: &XcyCurrencyV15,
    curve_index: usize,
    date: Date,
) -> Vec<(f64, Dual2<Q>)> {
    pillars
        .iter()
        .filter(|pillar| {
            &pillar.currency == domestic && pillar.curve_index == curve_index && pillar.date < date
        })
        .map(|pillar| (pillar.t, pillar.jet))
        .collect()
}

fn hazard_prefix<const Q: usize>(
    pillars: &[HazardPillar<Q>],
    domestic: &XcyCurrencyV15,
    curve_index: usize,
    date: Date,
) -> Vec<(f64, Dual2<Q>)> {
    pillars
        .iter()
        .filter(|pillar| {
            &pillar.currency == domestic && pillar.curve_index == curve_index && pillar.date < date
        })
        .map(|pillar| (pillar.t, pillar.jet))
        .collect()
}

fn discount_at<const Q: usize>(
    pillars: &[CurvePillar<Q>],
    domestic: &XcyCurrencyV15,
    date: Date,
) -> Option<Dual2<Q>> {
    pillars
        .iter()
        .rev()
        .find(|pillar| &pillar.currency == domestic && pillar.date == date)
        .map(|pillar| (-pillar.jet * pillar.t).exp())
}

fn fx_at<const Q: usize>(
    pillars: &[FxPillar<Q>],
    domestic: &XcyCurrencyV15,
    foreign: &XcyCurrencyV15,
    date: Date,
) -> Option<Dual2<Q>> {
    pillars
        .iter()
        .rev()
        .find(|pillar| {
            &pillar.domestic == domestic && &pillar.foreign == foreign && pillar.date == date
        })
        .map(|pillar| pillar.jet)
}

fn spot_at<const Q: usize>(
    pillars: &[FxPillar<Q>],
    domestic: &XcyCurrencyV15,
    foreign: &XcyCurrencyV15,
    as_of: Date,
) -> Option<Dual2<Q>> {
    fx_at(pillars, domestic, foreign, as_of)
}

fn basis_at<const Q: usize>(
    pillars: &[BasisPillar<Q>],
    domestic: &XcyCurrencyV15,
    foreign: &XcyCurrencyV15,
    date: Date,
) -> Option<(f64, Dual2<Q>)> {
    pillars
        .iter()
        .rev()
        .find(|pillar| {
            &pillar.domestic == domestic && &pillar.foreign == foreign && pillar.date == date
        })
        .map(|pillar| (pillar.t, pillar.jet))
}

fn update_max(value: f64, current: &mut f64) -> Result<(), XcyCurveQuoteErrorV15> {
    if !value.is_finite() {
        return Err(XcyCurveQuoteErrorV15::NonFiniteParity);
    }
    *current = (*current).max(value.abs());
    Ok(())
}

/// Bootstrap sequential OIS/IRS, CDS, FX-forward, and cross-currency-basis
/// pillars. Polished scalar roots are lifted by the exact second-order IFT.
pub fn try_bootstrap_xcy_curve_quotes_v15<const Q: usize>(
    spec: &XcyCurveQuoteSpecV15,
    quotes: [f64; Q],
) -> Result<XcyCurveQuotePullbackV15<Q>, XcyCurveQuoteErrorV15> {
    validate_slot_order(spec, Q)?;
    if quotes.iter().any(|x| !x.is_finite()) {
        return Err(XcyCurveQuoteErrorV15::InvalidInput(
            "non-finite quote".into(),
        ));
    }

    let mut curve_pillars = Vec::<CurvePillar<Q>>::new();
    let mut hazard_pillars = Vec::<HazardPillar<Q>>::new();
    let mut fx_pillars = Vec::<FxPillar<Q>>::new();
    let mut basis_pillars = Vec::<BasisPillar<Q>>::new();
    let mut jets = vec![Dual2::from_value(0.0); Q];
    let mut max_residual = 0.0;
    let mut parity_residual: f64 = 0.0;
    let mut min_derivative: f64 = f64::INFINITY;
    let mut max_derivative: f64 = 0.0;

    for (index, slot) in spec.slots.iter().enumerate() {
        let t = if matches!(slot.kind, XcyQuoteKindV15::FxForward) && slot.pillar_date == spec.as_of
        {
            0.0
        } else {
            year_fraction(spec.as_of, slot.pillar_date)?
        };
        let quote_normalized = quotes[index] / slot.quote_unit;
        if !quote_normalized.is_finite() {
            return Err(XcyCurveQuoteErrorV15::InvalidInput(
                "non-finite normalized quote".into(),
            ));
        }
        let quote_jet = Dual2::variable(quotes[index], index) / slot.quote_unit;
        let jet = match slot.kind {
            XcyQuoteKindV15::OnshoreCnyOis
            | XcyQuoteKindV15::OnshoreCnyIrs
            | XcyQuoteKindV15::OffshoreCnhOis
            | XcyQuoteKindV15::OffshoreHkdOis
            | XcyQuoteKindV15::OffshoreUsdOis
            | XcyQuoteKindV15::OffshoreCnhIrs
            | XcyQuoteKindV15::OffshoreHkdIrs
            | XcyQuoteKindV15::OffshoreUsdIrs => {
                let prefix = curve_prefix(
                    &curve_pillars,
                    &slot.domestic,
                    slot.curve_index,
                    slot.pillar_date,
                );
                let previous_date = prefix
                    .last()
                    .map(|(_, _)| {
                        curve_pillars
                            .iter()
                            .rev()
                            .find(|pillar| {
                                pillar.currency == slot.domestic
                                    && pillar.curve_index == slot.curve_index
                                    && pillar.date < slot.pillar_date
                            })
                            .map_or(spec.as_of, |pillar| pillar.date)
                    })
                    .unwrap_or(spec.as_of);
                let tau = (i64::from(slot.pillar_date.days()) - i64::from(previous_date.days()))
                    as f64
                    / 365.0;
                if !tau.is_finite() || tau <= 0.0 {
                    return Err(XcyCurveQuoteErrorV15::InvalidTriangularOrder);
                }
                let annuity = prefix
                    .iter()
                    .enumerate()
                    .map(|(position, (tm, pillar))| {
                        let tau_m = if position == 0 {
                            *tm
                        } else {
                            *tm - prefix[position - 1].0
                        };
                        tau_m * (-*tm * pillar.val).exp()
                    })
                    .sum::<f64>();
                let denominator = 1.0 + quote_normalized * tau;
                let numerator = 1.0 - quote_normalized * annuity;
                if denominator <= 0.0 || numerator <= 0.0 {
                    return Err(XcyCurveQuoteErrorV15::InvalidInput(
                        "non-positive implied discount factor".into(),
                    ));
                }
                let discount_factor = numerator / denominator;
                let root = -discount_factor.ln() / t;
                let derivative = |x: f64| {
                    let df = (-x * t).exp();
                    let denominator = annuity + tau * df;
                    t * df * (denominator + tau * (1.0 - df)) / (denominator * denominator)
                };
                let residual = |x: Dual2<Q>| {
                    let df = (-x * t).exp();
                    let mut denominator = Dual2::from_value(0.0);
                    for (position, (tm, pillar)) in prefix.iter().enumerate() {
                        let tau_m = if position == 0 {
                            *tm
                        } else {
                            *tm - prefix[position - 1].0
                        };
                        denominator += tau_m * (-*tm * *pillar).exp();
                    }
                    denominator += tau * df;
                    (1.0 - df) / denominator - quote_jet
                };
                let solved = solve_implicit_jet(root, &derivative, &residual)?;
                min_derivative = min_derivative.min(derivative(solved.val).abs());
                max_derivative = max_derivative.max(derivative(solved.val).abs());
                let final_residual = residual(solved).val().abs();
                update_max(final_residual, &mut max_residual)?;
                curve_pillars.push(CurvePillar {
                    currency: slot.domestic.clone(),
                    curve_index: slot.curve_index,
                    date: slot.pillar_date,
                    t,
                    jet: solved,
                });
                solved
            }
            XcyQuoteKindV15::ParCds => {
                const RECOVERY: f64 = 0.4;
                let prefix = hazard_prefix(
                    &hazard_pillars,
                    &slot.domestic,
                    slot.curve_index,
                    slot.pillar_date,
                );
                let previous_date = hazard_pillars
                    .iter()
                    .rev()
                    .find(|pillar| {
                        pillar.currency == slot.domestic
                            && pillar.curve_index == slot.curve_index
                            && pillar.date < slot.pillar_date
                    })
                    .map_or(spec.as_of, |pillar| pillar.date);
                let tau = (i64::from(slot.pillar_date.days()) - i64::from(previous_date.days()))
                    as f64
                    / 365.0;
                let annuity = prefix
                    .iter()
                    .map(|(tm, pillar)| {
                        let tau_m = prefix
                            .iter()
                            .position(|(candidate, _)| candidate.to_bits() == tm.to_bits())
                            .map_or(*tm, |pos| {
                                if pos == 0 {
                                    *tm
                                } else {
                                    *tm - prefix[pos - 1].0
                                }
                            });
                        tau_m * (-*tm * pillar.val).exp()
                    })
                    .sum::<f64>();
                let denominator = (1.0 - RECOVERY) + quote_normalized * tau;
                let numerator = (1.0 - RECOVERY) - quote_normalized * annuity;
                if denominator <= 0.0 || numerator <= 0.0 || tau <= 0.0 {
                    return Err(XcyCurveQuoteErrorV15::InvalidInput(
                        "non-positive implied survival probability".into(),
                    ));
                }
                let survival = numerator / denominator;
                let root = -survival.ln() / t;
                let derivative = |h: f64| {
                    let survival = (-h * t).exp();
                    let denominator = annuity + tau * survival;
                    (1.0 - RECOVERY) * t * survival * (denominator + tau * (1.0 - survival))
                        / (denominator * denominator)
                };
                let residual = |h: Dual2<Q>| {
                    let survival = (-h * t).exp();
                    let mut denominator = Dual2::from_value(0.0);
                    for (position, (tm, pillar)) in prefix.iter().enumerate() {
                        let tau_m = if position == 0 {
                            *tm
                        } else {
                            *tm - prefix[position - 1].0
                        };
                        denominator += tau_m * (-*tm * *pillar).exp();
                    }
                    denominator += tau * survival;
                    (1.0 - RECOVERY) * (1.0 - survival) / denominator - quote_jet
                };
                let solved = solve_implicit_jet(root, &derivative, &residual)?;
                min_derivative = min_derivative.min(derivative(solved.val).abs());
                max_derivative = max_derivative.max(derivative(solved.val).abs());
                update_max(residual(solved).val().abs(), &mut max_residual)?;
                hazard_pillars.push(HazardPillar {
                    currency: slot.domestic.clone(),
                    curve_index: slot.curve_index,
                    date: slot.pillar_date,
                    t,
                    jet: solved,
                });
                solved
            }
            XcyQuoteKindV15::FxForward => {
                if quote_normalized <= 0.0 {
                    return Err(XcyCurveQuoteErrorV15::InvalidInput(
                        "FX forward must be positive".into(),
                    ));
                }
                let solved = quote_jet;
                update_max((solved.val - quote_normalized).abs(), &mut max_residual)?;
                let foreign = slot.foreign.as_ref().ok_or_else(|| {
                    XcyCurveQuoteErrorV15::InvalidInput(
                        "FX forward requires foreign currency".into(),
                    )
                })?;
                fx_pillars.push(FxPillar {
                    domestic: slot.domestic.clone(),
                    foreign: foreign.clone(),
                    date: slot.pillar_date,
                    jet: solved,
                });
                if let (Some((basis_t, basis)), Some(domestic_df), Some(foreign_df)) = (
                    basis_at(&basis_pillars, &slot.domestic, foreign, slot.pillar_date),
                    discount_at(&curve_pillars, &slot.domestic, slot.pillar_date),
                    discount_at(&curve_pillars, foreign, slot.pillar_date),
                ) && let Some(spot) = spot_at(&fx_pillars, &slot.domestic, foreign, spec.as_of)
                {
                    let residual = verify_cross_currency_parity_v15(
                        solved.val,
                        spot.val,
                        domestic_df.val,
                        foreign_df.val,
                        basis.val,
                        basis_t,
                    )?;
                    parity_residual = parity_residual.max(residual.abs());
                }
                solved
            }
            XcyQuoteKindV15::CrossCurrencyBasis => {
                let foreign = slot.foreign.as_ref().ok_or_else(|| {
                    XcyCurveQuoteErrorV15::InvalidInput("basis requires foreign currency".into())
                })?;
                let domestic_df = discount_at(&curve_pillars, &slot.domestic, slot.pillar_date);
                let foreign_df = discount_at(&curve_pillars, foreign, slot.pillar_date);
                let df_ratio = match (domestic_df, foreign_df) {
                    (Some(domestic), Some(foreign)) => domestic / foreign,
                    _ => Dual2::from_value(1.0),
                };
                if !df_ratio.val.is_finite() || df_ratio.val <= 0.0 {
                    return Err(XcyCurveQuoteErrorV15::InvalidInput(
                        "invalid covered-interest parity discount ratio".into(),
                    ));
                }
                let one_plus = 1.0 + quote_normalized * t * df_ratio.val;
                if !one_plus.is_finite() || one_plus <= 0.0 {
                    return Err(XcyCurveQuoteErrorV15::InvalidInput(
                        "cross-currency basis has non-positive exponential".into(),
                    ));
                }
                let root = one_plus.ln() / t;
                let derivative = |basis: f64| (basis * t).exp() * t;
                let residual_fn =
                    |basis: Dual2<Q>| (basis * t).exp() - 1.0 - quote_jet * t * df_ratio;
                let solved = solve_implicit_jet(root, &derivative, &residual_fn)?;
                min_derivative = min_derivative.min(derivative(solved.val).abs());
                max_derivative = max_derivative.max(derivative(solved.val).abs());
                update_max(residual_fn(solved).val().abs(), &mut max_residual)?;
                basis_pillars.push(BasisPillar {
                    domestic: slot.domestic.clone(),
                    foreign: foreign.clone(),
                    date: slot.pillar_date,
                    t,
                    jet: solved,
                });
                if let (Some(domestic_df), Some(foreign_df), Some(fx)) = (
                    discount_at(&curve_pillars, &slot.domestic, slot.pillar_date),
                    discount_at(&curve_pillars, foreign, slot.pillar_date),
                    fx_at(&fx_pillars, &slot.domestic, foreign, slot.pillar_date),
                ) && let Some(spot) = spot_at(&fx_pillars, &slot.domestic, foreign, spec.as_of)
                {
                    let residual = verify_cross_currency_parity_v15(
                        fx.val,
                        spot.val,
                        domestic_df.val,
                        foreign_df.val,
                        solved.val,
                        t,
                    )?;
                    parity_residual = parity_residual.max(residual.abs());
                }
                solved
            }
        };
        jets[index] = jet;
    }

    if !parity_residual.is_finite() {
        return Err(XcyCurveQuoteErrorV15::NonFiniteParity);
    }
    let scaled_condition = if min_derivative.is_finite() && min_derivative > 0.0 {
        (max_derivative / min_derivative).max(1.0)
    } else {
        1.0
    };
    let hessian_symmetric = jets.iter().all(|jet| {
        (0..Q).all(|i| {
            (0..Q).all(|j| {
                let scale = jet.d2[i][j].abs().max(jet.d2[j][i].abs()).max(1.0);
                (jet.d2[i][j] - jet.d2[j][i]).abs() <= 1e-12 * scale
            })
        })
    });
    Ok(XcyCurveQuotePullbackV15 {
        spec: spec.clone(),
        quote_values: quotes,
        quote_units: spec.slots.iter().map(|slot| slot.quote_unit).collect(),
        pillar_jets: jets,
        max_scaled_solve_residual: max_residual,
        scaled_condition,
        parity_residual,
        hessian_symmetric,
    })
}

pub use try_bootstrap_xcy_curve_quotes_v15 as bootstrap_xcy_curve_quotes_v15;
