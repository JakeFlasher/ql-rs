//! Checked cross-currency quote pullbacks.
//!
//! The CNY/CNH distinction is deliberately kept local to this additive API;
//! the legacy `ccb::Currency` enum predates CNH and is therefore not widened.
//! Quotes are domestic-per-foreign and the basis is added to the domestic
//! minus foreign continuously compounded rate.

use ql_ad::{Dual2, Real};
use ql_math::scaled_math::mul_ratio;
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
    /// Legacy diagnostic: zero also means no applicable parity comparison.
    /// Use `check_xcy_parity_v16` to distinguish that case from checked parity.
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

fn covered_forward<T: Real>(
    spot: T,
    domestic: T,
    foreign: T,
    exponent: T,
) -> Result<T, XcyCurveQuoteErrorV15> {
    if !(-745.0..=709.0).contains(&exponent.val()) {
        return Err(XcyCurveQuoteErrorV15::ExponentOverflow);
    }
    let value = if [spot, domestic, foreign]
        .iter()
        .all(|x| (1e-60..=1e60).contains(&x.val()))
        && exponent.val().abs() <= 100.
    {
        spot * foreign / domestic * exponent.exp()
    } else {
        // Put the carry on the factor that stays closest to one. Splitting
        // the exponential avoids losing precision in the subnormal tail.
        let up = (exponent * 0.5).exp();
        let down = (-exponent * 0.5).exp();
        let s = (spot.val().ln() + exponent.val()).abs();
        let f = (foreign.val().ln() + exponent.val()).abs();
        let d = (domestic.val().ln() - exponent.val()).abs();
        if s <= f.min(d) {
            mul_ratio(mul_ratio(spot, up, down), foreign, domestic)
        } else if f <= d {
            mul_ratio(spot, mul_ratio(foreign, up, down), domestic)
        } else {
            mul_ratio(spot, foreign, mul_ratio(domestic, down, up))
        }
    };
    (value.val() > 0. && value.all_lanes_finite())
        .then_some(value)
        .ok_or(XcyCurveQuoteErrorV15::NonFiniteParity)
}

fn forward_from_discounts<T: Real>(
    spot: T,
    domestic: T,
    foreign: T,
    basis: T,
    time: f64,
) -> Result<T, XcyCurveQuoteErrorV15> {
    if !time.is_finite()
        || time < 0.
        || !basis.all_lanes_finite()
        || [spot, domestic, foreign]
            .iter()
            .any(|v| !v.all_lanes_finite() || v.val() <= 0.)
    {
        return Err(XcyCurveQuoteErrorV15::InvalidInput(
            "non-positive spot/discount or invalid basis/time".into(),
        ));
    }
    covered_forward(spot, domestic, foreign, basis * time)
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
    forward_from_discounts(
        spot_domestic_per_foreign,
        domestic_discount,
        foreign_discount,
        basis,
        time_years,
    )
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
    covered_forward(spot_domestic_per_foreign, 1., 1., exponent)
}

pub fn cross_currency_forward_dual2_v15<const Q: usize>(
    spot_domestic_per_foreign: Dual2<Q>,
    domestic_discount: Dual2<Q>,
    foreign_discount: Dual2<Q>,
    basis: Dual2<Q>,
    time_years: f64,
) -> Result<Dual2<Q>, XcyCurveQuoteErrorV15> {
    forward_from_discounts(
        spot_domestic_per_foreign,
        domestic_discount,
        foreign_discount,
        basis,
        time_years,
    )
}

struct ParPrefix<const Q: usize> {
    last_date: Date,
    annuity: Dual2<Q>,
    last_df: f64,
    last_quote: f64,
}

impl<const Q: usize> ParPrefix<Q> {
    fn append(
        &mut self,
        date: Date,
        time: f64,
        quote: Dual2<Q>,
        credit: bool,
    ) -> Result<(Dual2<Q>, f64), XcyCurveQuoteErrorV15> {
        if date <= self.last_date {
            return Err(XcyCurveQuoteErrorV15::InvalidTriangularOrder);
        }
        let tau = year_fraction(self.last_date, date)?;
        let lgd = if credit { 0.6 } else { 1. };
        // Flat survival from the last date gives the smallest admissible
        // next CDS spread. Comparing quotes also resolves tiny hazards.
        if credit
            && quote.val
                < self.last_quote * (self.annuity.val / (self.annuity.val + tau * self.last_df))
        {
            return Err(XcyCurveQuoteErrorV15::InvalidInput(
                "increasing CDS survival probability".into(),
            ));
        }
        // q(A + tau D) = lgd (1−D). Work in log discounts so small
        // or overnight quotes survive even when D rounds to one.
        let q = quote / lgd;
        let paid = q * self.annuity;
        let due = q * tau;
        if paid.val >= 1. || due.val <= -1. {
            return Err(XcyCurveQuoteErrorV15::InvalidInput(
                "non-positive implied discount or survival".into(),
            ));
        }
        let rate = (due.ln_1p() - (-paid).ln_1p()) / time;
        let log_df = -rate * time;
        let df = log_df.exp();
        self.annuity += df * tau;
        if !df.all_lanes_finite() || df.val <= 0. || !self.annuity.all_lanes_finite() {
            return Err(XcyCurveQuoteErrorV15::NonFiniteParity);
        }
        self.last_date = date;
        self.last_df = df.val;
        self.last_quote = quote.val;
        let residual = -lgd * log_df.val.exp_m1() / self.annuity.val - quote.val;
        Ok((rate, residual))
    }
}

struct CurvePillar<const Q: usize> {
    currency: XcyCurrencyV15,
    curve_index: usize,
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

fn discount_at<const Q: usize>(
    pillars: &[CurvePillar<Q>],
    domestic: &XcyCurrencyV15,
    t: f64,
) -> Option<Dual2<Q>> {
    let mut rows = pillars.iter().filter(|p| &p.currency == domestic);
    let first = rows.clone().next()?;
    if rows.clone().any(|p| p.curve_index != first.curve_index) {
        return None;
    }
    let mut left_t = 0.0;
    let mut left_log = Dual2::from_value(0.0);
    for p in rows.clone() {
        let right_log = -p.jet * p.t;
        if t == p.t {
            return Some(right_log.exp());
        }
        if t < p.t {
            return Some(
                (left_log + (right_log - left_log) * ((t - left_t) / (p.t - left_t))).exp(),
            );
        }
        left_t = p.t;
        left_log = right_log;
    }
    Some((-rows.next_back()?.jet * t).exp())
}

fn update_max(value: f64, current: &mut f64) -> Result<(), XcyCurveQuoteErrorV15> {
    if !value.is_finite() {
        return Err(XcyCurveQuoteErrorV15::NonFiniteParity);
    }
    *current = (*current).max(value.abs());
    Ok(())
}

/// Simplified compatibility bootstrap: CDS has fixed 40% recovery and no
/// discount-bound schedule; IRS is a single-curve par helper. Standalone basis
/// diagnostics retain the unit discount-ratio fallback. Use the scheduled
/// curve binding for explicitly resolved discount/projection/CDS legs.
/// Closed-form triangular solves propagate both derivative orders directly.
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
    let mut prefixes = BTreeMap::<(XcyCurrencyV15, usize, bool), ParPrefix<Q>>::new();
    let mut fx_pillars = BTreeMap::new();
    let mut basis_pillars = BTreeMap::new();
    let mut jets = vec![Dual2::from_value(0.0); Q];
    let mut max_residual = 0.0;
    let mut parity_residual: f64 = 0.0;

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
            | XcyQuoteKindV15::OffshoreUsdIrs
            | XcyQuoteKindV15::ParCds => {
                let credit = slot.kind == XcyQuoteKindV15::ParCds;
                let prefix = prefixes
                    .entry((slot.domestic.clone(), slot.curve_index, credit))
                    .or_insert_with(|| ParPrefix {
                        last_date: spec.as_of,
                        annuity: Dual2::from_value(0.),
                        last_df: 1.,
                        last_quote: 0.,
                    });
                let (solved, residual) = prefix.append(slot.pillar_date, t, quote_jet, credit)?;
                update_max(residual, &mut max_residual)?;
                if matches!(
                    slot.kind,
                    XcyQuoteKindV15::OnshoreCnyOis
                        | XcyQuoteKindV15::OffshoreCnhOis
                        | XcyQuoteKindV15::OffshoreHkdOis
                        | XcyQuoteKindV15::OffshoreUsdOis
                ) {
                    curve_pillars.push(CurvePillar {
                        currency: slot.domestic.clone(),
                        curve_index: slot.curve_index,
                        t,
                        jet: solved,
                    });
                }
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
                fx_pillars.insert((&slot.domestic, foreign, slot.pillar_date), solved.val);
                solved
            }
            XcyQuoteKindV15::CrossCurrencyBasis => {
                let foreign = slot.foreign.as_ref().ok_or_else(|| {
                    XcyCurveQuoteErrorV15::InvalidInput("basis requires foreign currency".into())
                })?;
                let domestic_df = discount_at(&curve_pillars, &slot.domestic, t);
                let foreign_df = discount_at(&curve_pillars, foreign, t);
                let df_ratio = match (domestic_df, foreign_df) {
                    (Some(domestic), Some(foreign)) => domestic / foreign,
                    _ => Dual2::from_value(1.0),
                };
                if !df_ratio.val.is_finite() || df_ratio.val <= 0.0 {
                    return Err(XcyCurveQuoteErrorV15::InvalidInput(
                        "invalid covered-interest parity discount ratio".into(),
                    ));
                }
                let spread = quote_jet * t * df_ratio;
                if !spread.val.is_finite() || spread.val <= -1. {
                    return Err(XcyCurveQuoteErrorV15::InvalidInput(
                        "cross-currency basis has non-positive exponential".into(),
                    ));
                }
                let solved = spread.ln_1p() / t;
                update_max((solved.val * t).exp_m1() - spread.val, &mut max_residual)?;
                basis_pillars.insert((&slot.domestic, foreign, slot.pillar_date), solved.val);
                solved
            }
        };
        if !jet.all_lanes_finite() {
            return Err(XcyCurveQuoteErrorV15::NonFiniteParity);
        }
        if matches!(
            slot.kind,
            XcyQuoteKindV15::FxForward | XcyQuoteKindV15::CrossCurrencyBasis
        ) && let Some(foreign) = &slot.foreign
            && let Some(&basis) = basis_pillars.get(&(&slot.domestic, foreign, slot.pillar_date))
            && let Some(&fx) = fx_pillars.get(&(&slot.domestic, foreign, slot.pillar_date))
            && let Some(&spot) = fx_pillars.get(&(&slot.domestic, foreign, spec.as_of))
            && let Some(domestic_df) = discount_at(&curve_pillars, &slot.domestic, t)
            && let Some(foreign_df) = discount_at(&curve_pillars, foreign, t)
        {
            let residual = verify_cross_currency_parity_v15(
                fx,
                spot,
                domestic_df.val,
                foreign_df.val,
                basis,
                t,
            )?;
            update_max(residual, &mut parity_residual)?;
        }
        jets[index] = jet;
    }

    // Full normalized implicit solution Jacobian, not the ratio of diagonal
    // slopes. cond(J^-1) = cond(J); quote units cancel before the SVD.
    let inverse = nalgebra::DMatrix::from_fn(Q, Q, |i, j| jets[i].d1[j] * spec.slots[j].quote_unit);
    if !inverse.iter().all(|v| v.is_finite()) {
        return Err(XcyCurveQuoteErrorV15::NonFiniteParity);
    }
    let singular = inverse.svd(false, false).singular_values;
    let scaled_condition = singular.max() / singular.min();
    if !scaled_condition.is_finite() {
        return Err(XcyCurveQuoteErrorV15::InvalidInput(
            "singular calibration Jacobian".into(),
        ));
    }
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

/// Explicit single-currency scheduled binding for an XCY calibration graph.
/// The native cross-currency graph composes these blocks without inventing
/// recovery, coupon accruals, or discount/projection dependencies.
#[derive(Clone, Debug, PartialEq)]
pub struct XcyScheduledCurveSpecV16 {
    pub currency: XcyCurrencyV15,
    pub calibration: super::curve_quote::ConvertibleCurveQuoteSpecV14,
}

impl XcyScheduledCurveSpecV16 {
    fn validate_currency(&self) -> Result<(), XcyCurveQuoteErrorV15> {
        if XcyCurrencyV15::try_from(&self.calibration.currency)? != self.currency {
            return Err(XcyCurveQuoteErrorV15::InvalidInput(
                "scheduled currency binding mismatch".into(),
            ));
        }
        Ok(())
    }
}

pub fn try_bootstrap_xcy_scheduled_curve_v16<const Q: usize>(
    spec: &XcyScheduledCurveSpecV16,
    quotes: [f64; Q],
    config: &super::curve_quote::ConvertibleCurveBootstrapConfigV14,
) -> Result<super::curve_quote::ConvertibleCurveQuotePullbackV14<Q>, XcyCurveQuoteErrorV15> {
    spec.validate_currency()?;
    super::curve_quote::bootstrap_convertible_curve_quotes_v14(&spec.calibration, quotes, config)
        .map_err(|e| XcyCurveQuoteErrorV15::InvalidInput(e.to_string()))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum XcyParityCheckV16 {
    Checked { scaled_residual: f64 },
    NotApplicable,
}

/// A missing spot denotes a standalone quote, not an affirmative parity proof.
/// Once a spot is supplied, both explicitly selected discount legs are required.
pub fn check_xcy_parity_v16(
    forward: f64,
    spot: Option<f64>,
    domestic_discount: Option<f64>,
    foreign_discount: Option<f64>,
    basis: f64,
    time_years: f64,
    tolerance: f64,
) -> Result<XcyParityCheckV16, XcyCurveQuoteErrorV15> {
    if !forward.is_finite()
        || forward <= 0.0
        || !tolerance.is_finite()
        || tolerance < 0.0
        || !basis.is_finite()
        || !time_years.is_finite()
        || time_years < 0.0
    {
        return Err(XcyCurveQuoteErrorV15::InvalidInput(
            "invalid parity input".into(),
        ));
    }
    let Some(spot) = spot else {
        return Ok(XcyParityCheckV16::NotApplicable);
    };
    let (Some(domestic), Some(foreign)) = (domestic_discount, foreign_discount) else {
        return Err(XcyCurveQuoteErrorV15::InvalidInput(
            "missing bound discount leg".into(),
        ));
    };
    let expected = cross_currency_forward_v15(spot, domestic, foreign, basis, time_years)?;
    let residual = (forward - expected) / forward.abs().max(expected.abs());
    if !residual.is_finite() || residual.abs() > tolerance {
        return Err(XcyCurveQuoteErrorV15::InvalidInput(
            "inconsistent covered-interest parity".into(),
        ));
    }
    Ok(XcyParityCheckV16::Checked {
        scaled_residual: residual,
    })
}

/// Interpolate the explicitly selected curve; no last-IRS or missing-leg fallback.
pub fn xcy_scheduled_discount_v16<T: Real>(
    spec: &XcyScheduledCurveSpecV16,
    curves: &super::curve_quote::ConvertibleCurveSetV14<T>,
    discount_curve: usize,
    date: Date,
) -> Result<T, XcyCurveQuoteErrorV15> {
    ql_ad::TapeScope::rollback_on_err(|| {
        use super::curve_quote::ConvertibleCurveRoleV14;
        use ql_curves::YieldTermStructure;
        spec.validate_currency()?;
        if date < spec.calibration.as_of {
            return Err(XcyCurveQuoteErrorV15::InvalidInput(
                "discount date precedes valuation".into(),
            ));
        }
        let block = spec
            .calibration
            .curves
            .iter()
            .filter(|b| !matches!(b.role, ConvertibleCurveRoleV14::Credit { .. }))
            .nth(discount_curve)
            .filter(|b| matches!(b.role, ConvertibleCurveRoleV14::Discount))
            .ok_or_else(|| {
                XcyCurveQuoteErrorV15::InvalidInput("not a bound discount curve".into())
            })?;
        let curve = curves
            .discount_and_projection
            .get(discount_curve)
            .ok_or_else(|| XcyCurveQuoteErrorV15::InvalidInput("missing discount curve".into()))?;
        if curve.reference_date != spec.calibration.as_of
            || curve.times.is_empty()
            || curve.times.len() != curve.discounts.len()
            || curve.times.len() != block.pillar_dates.len()
            || curve.times.windows(2).any(|p| p[0] >= p[1])
            || curve
                .times
                .iter()
                .zip(&block.pillar_dates)
                .any(|(&t, &date)| year_fraction(curve.reference_date, date) != Ok(t))
            || curve
                .discounts
                .iter()
                .any(|d| !d.all_lanes_finite() || d.val() <= 0.)
        {
            return Err(XcyCurveQuoteErrorV15::InvalidInput(
                "discount curve does not match the scheduled pillars".into(),
            ));
        }
        let t = (i64::from(date.days()) - i64::from(spec.calibration.as_of.days())) as f64 / 365.0;
        let value = curve.discount_factor(t);
        if !value.all_lanes_finite() || value.val() <= 0.0 {
            return Err(XcyCurveQuoteErrorV15::NonFiniteParity);
        }
        Ok(value)
    })
}

pub use self::{
    XcyCurrencyV15 as XcyCurrency, XcyCurveQuoteErrorV15 as XcyCurveQuoteError,
    XcyCurveQuotePullbackV15 as XcyCurveQuotePullback, XcyCurveQuoteSpecV15 as XcyCurveQuoteSpec,
    XcyScheduledCurveSpecV16 as XcyScheduledCurveSpec,
    try_bootstrap_xcy_curve_quotes_v15 as bootstrap_xcy_curve_quotes,
    try_bootstrap_xcy_curve_quotes_v15 as try_bootstrap_xcy_curve_quotes,
    try_bootstrap_xcy_scheduled_curve_v16 as try_bootstrap_xcy_scheduled_curve,
    xcy_scheduled_discount_v16 as xcy_scheduled_discount,
};
