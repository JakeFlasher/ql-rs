//! Prepared finite-grid collateral/hedge proposals. Bounds certify the rounded
//! binary64 program, not a continuous optimum. IM and market capital are labelled proxies.

use crate::cb_ascot_xva::capital_margin_bnb::{
    CapitalCertifiedIntervalV15 as Interval, attribute_capital,
};
use crate::cb_ascot_xva::curve_quote::scheduled_helper_residual_v16;
use crate::cb_ascot_xva::curve_quote::*;
use crate::cb_ascot_xva::qccp_clearing_frtb_bnb::same_jet;
use ql_ad::{Dual2, Real, ScaledJetCoeff};
use ql_curves::YieldTermStructure;
use ql_math::sample_moments::OrderedRiskSum;
use ql_time::Date;
use ql_xva::sa_ccr_capital::RegulatoryProfileV15;
use ql_xva::*;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::{Add, Div, Mul, Sub};

pub const SA_CVA_OUTPUT_NAMES_V16: [&str; 15] = [
    "accounting_cva",
    "accounting_dva",
    "fva",
    "mva",
    "ccr_rwa",
    "sa_cva_capital",
    "ba_cva_comparison",
    "selected_cva_rwa",
    "market_rwa",
    "required_capital",
    "initial_margin",
    "kva",
    "hedge_novation_cost_pv",
    "transformation_cost_pv",
    "objective",
];
pub const SA_CVA_PROOF_SCOPE_V16: &str = "rounded binary64 finite canonical-prefix grid; branch-local winner; nonnegative PFE/MVA partial objective bound";
pub const SA_CVA_MODEL_SCOPE_V16: &str = "analytic exposure primitives; Basel SA-CVA; explicit-time SA-CCR; checked sensitivity-IM and market-RWA proxies; branch-local proposal risk";

#[derive(Clone, Debug, thiserror::Error, PartialEq)]
pub enum SaCvaCollateralErrorV16 {
    #[error("invalid joint proposal: {0}")]
    InvalidInput(String),
    #[error("financial evaluator: {0}")]
    Financial(String),
    #[error("unsupported derivative order")]
    UnsupportedDerivativeOrder,
}
type ResultV16<T> = Result<T, SaCvaCollateralErrorV16>;
fn invalid(message: &str) -> SaCvaCollateralErrorV16 {
    SaCvaCollateralErrorV16::InvalidInput(message.into())
}
fn financial(error: impl std::fmt::Display) -> SaCvaCollateralErrorV16 {
    SaCvaCollateralErrorV16::Financial(error.to_string())
}

#[derive(Clone, Debug, PartialEq)]
pub struct SaCvaQuoteCoordinateV16 {
    pub id: String,
    pub raw_value: f64,
    /// Helpers consume raw_value / unit. Output derivatives remain in raw coordinates.
    pub unit: f64,
    pub display_bump: f64,
}

/// Native graph nodes follow the scheduled single-currency blocks. FX is domestic per foreign.
#[derive(Clone, Debug, PartialEq)]
pub enum SaCvaStateNodeV16 {
    Quote {
        coordinate: usize,
    },
    Discount {
        curve: usize,
        years: f64,
    },
    Survival {
        curve: usize,
        years: f64,
    },
    FxForward {
        spot: usize,
        domestic: usize,
        foreign: usize,
        basis: usize,
        years: f64,
    },
    ImpliedBasis {
        forward: usize,
        spot: usize,
        domestic: usize,
        foreign: usize,
        years: f64,
    },
}
#[derive(Clone, Debug, PartialEq)]
pub struct SaCvaScheduledGraphV16 {
    pub calibration: ConvertibleCurveQuoteSpecV14,
    pub bootstrap: ConvertibleCurveBootstrapConfigV14,
    /// Currency for each calibration block, including credit blocks.
    pub curve_currencies: Vec<String>,
    pub states: Vec<SaCvaStateNodeV16>,
}

/// Analytic monomial in calibrated state. Sensitivity functions use the same
/// expression algebra, so their Dual2 Hessians retain higher pricing contractions.
#[derive(Clone, Debug, PartialEq)]
pub struct SaCvaAnalyticTermV16 {
    pub coefficient: f64,
    pub powers: Vec<(usize, i32)>,
}
#[derive(Clone, Debug, PartialEq, Default)]
pub struct SaCvaAnalyticValueV16(pub Vec<SaCvaAnalyticTermV16>);
impl SaCvaAnalyticValueV16 {
    pub fn constant(value: f64) -> Self {
        Self(vec![SaCvaAnalyticTermV16 {
            coefficient: value,
            powers: vec![],
        }])
    }
    fn evaluate<T: Real>(&self, states: &[T]) -> ResultV16<T> {
        let mut sum = OrderedRiskSum::default();
        for term in &self.0 {
            if !term.coefficient.is_finite() {
                return Err(invalid("analytic term"));
            }
            let mut product = T::from_f64(term.coefficient);
            for &(i, power) in &term.powers {
                if i >= states.len() || power.unsigned_abs() > 16 {
                    return Err(invalid("analytic term"));
                }
                let state = states[i];
                if power < 0 && state.val() == 0.0 {
                    return Err(invalid("singular analytic primitive"));
                }
                let mut p = T::one();
                for _ in 0..power.unsigned_abs() {
                    p *= state;
                }
                product = if power < 0 { product / p } else { product * p };
            }
            sum.add(product);
        }
        let value = sum.value();
        if value.all_lanes_finite() {
            Ok(value)
        } else {
            Err(invalid("nonfinite primitive lanes"))
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SaCvaLegalSetV16 {
    pub id: String,
    pub counterparty: String,
    pub own_party: String,
    pub currency: String,
    pub governing_agreement: String,
    pub ccr_risk_weight: f64,
    pub ba_sector: BaCvaSectorV16,
    pub quality: SaCvaQualityV16,
    pub maturity: f64,
    pub margined: bool,
    pub mpor_years: f64,
    pub threshold: f64,
    pub mta: f64,
    /// Signed net independent collateral held, positive for receipts.
    pub nica: f64,
    pub collateral_cap: f64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct SaCvaUnitV16Model {
    pub id: String,
    pub legal_set: String,
    pub lots: u32,
    pub face: f64,
    /// Remaining trade maturity in years.
    pub maturity: f64,
    pub asset_class: SaCcrAssetClass,
    pub is_long: bool,
    pub option: Option<SaCcrOptionSpec<f64>>,
    pub mtm: SaCvaAnalyticValueV16,
    pub accounting_cva: SaCvaAnalyticValueV16,
    pub accounting_dva: SaCvaAnalyticValueV16,
    /// Ordered factor IDs resolved once; analytic regulatory sensitivity functions.
    pub sensitivities: Vec<(String, SaCvaAnalyticValueV16)>,
    pub market_rwa: SaCvaAnalyticValueV16,
}
#[derive(Clone, Debug, PartialEq)]
pub struct SaCvaHedgeTradeV16 {
    pub trade_id: String,
    /// Provider unit: carries CCR, accounting CVA/DVA and margin even when recognized.
    /// Negative lots reverse MTM, direction and sensitivities. Fees, market RWA
    /// and the supplied per-lot accounting CVA/DVA remain gross.
    pub provider_unit: String,
    /// Factors outside the hedge designation require zero coefficients, even at zero lots.
    pub sensitivities: Vec<(String, SaCvaAnalyticValueV16)>,
    pub execution_pv_per_lot: SaCvaAnalyticValueV16,
    pub index: Option<SaCvaIndexSpecV16>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaCvaProtectionMethodV16 {
    DerivativeMargin,
    Simple,
    ComprehensiveSft,
}
#[derive(Clone, Debug, PartialEq)]
pub struct SaCvaCollateralAssetV16 {
    pub id: String,
    pub owner: String,
    pub custodian: String,
    pub inventory: f64,
    pub encumbered: f64,
    pub segregated: bool,
    pub reusable: bool,
    pub nfra_annex7_eligible: bool,
    pub eligible_sets: Vec<String>,
    /// For unmargined Basel sets, use the longest live derivative maturity
    /// at 250 business days per year, retaining fractional days. An empty set
    /// uses the supplied remargin interval. Both horizons are capped at 250
    /// business days and the combined security and FX haircut at 100%.
    pub terms: CollateralTermsV16,
    pub price_reporting: SaCvaAnalyticValueV16,
    pub protection_method: SaCvaProtectionMethodV16,
    pub protection_original_years: f64,
    pub protection_residual_years: f64,
    /// Effective earliest termination, including calls, if present.
    pub termination_years: Option<f64>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct SaCvaCollateralAllocationV16 {
    pub asset: String,
    pub legal_set: String,
    pub units: f64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct SaCvaTransformationV16 {
    pub input_asset: String,
    pub output_asset: String,
    pub input_per_unit: f64,
    pub output_per_unit: f64,
    pub provider_unit: String,
    /// Cash received per upgrade in the financing provider's CSA currency,
    /// expressed in reporting units. The output asset tracks inventory separately.
    pub financing_principal: f64,
    pub funding_and_fee_pv: SaCvaAnalyticValueV16,
    pub max_units: u32,
    pub method: SaCvaProtectionMethodV16,
    pub haircut_floor_supported: bool,
}
#[derive(Clone, Debug, PartialEq)]
pub struct SaCvaNovationV16 {
    pub unit: String,
    pub destination: String,
    pub consent: bool,
    pub max_lots: u32,
    pub execution_pv_per_lot: SaCvaAnalyticValueV16,
}
#[derive(Clone, Debug, PartialEq, Default)]
pub struct SaCvaDecisionDomainV16 {
    pub single_name_lots: Vec<i64>,
    pub index_lots: Vec<i64>,
    pub market_lots: Vec<i64>,
    pub collateral_bundles: Vec<Vec<SaCvaCollateralAllocationV16>>,
    pub upgrade_units: Vec<u32>,
    pub novation_lots: Vec<u32>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct SaCvaEconomicsV16 {
    pub profile: RegulatoryProfileV15,
    pub collateral_profile: CollateralProfileV16,
    pub capital_ratio: f64,
    pub discounted_hurdle_annuity: f64,
    pub funding_annuity: f64,
    pub im_funding_annuity: f64,
    pub capital_cap: f64,
    pub im_cap: f64,
    pub im_model: CheckedSensitivityImModel,
    pub im_version: String,
    pub unallocated_market_rwa: SaCvaAnalyticValueV16,
    pub repriced_curvature: bool,
}
#[derive(Clone, Debug, PartialEq)]
pub struct SaCvaCollateralContextV16 {
    pub as_of: Date,
    pub scenario_tag: String,
    pub reporting_currency: String,
    pub parameter_version: String,
    pub quotes: Vec<SaCvaQuoteCoordinateV16>,
    pub graph: SaCvaScheduledGraphV16,
    pub sa_cva: SaCvaSpecV16,
    pub legal_sets: Vec<SaCvaLegalSetV16>,
    pub units: Vec<SaCvaUnitV16Model>,
    /// Exactly three whole trades when hedge axes are present, in single/index/market order.
    pub hedges: Vec<SaCvaHedgeTradeV16>,
    pub assets: Vec<SaCvaCollateralAssetV16>,
    pub transformation: Option<SaCvaTransformationV16>,
    pub novation: Option<SaCvaNovationV16>,
    pub domain: SaCvaDecisionDomainV16,
    pub economics: SaCvaEconomicsV16,
}
#[derive(Clone, Debug, PartialEq)]
pub struct SaCvaCollateralBnbSpecV16<const Q: usize> {
    pub context: SaCvaCollateralContextV16,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaCvaCollateralSearchStatusV16 {
    GlobalGridOptimum,
    InfeasibleGrid,
    BudgetLimited,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SaCvaCollateralParityV16 {
    pub parity_diff: f64,
    pub financial_bits_equal: bool,
}

/// Private checked adapter: sum helpers need a finite-result check *before*
/// next_down/next_up (infinity.next_down() is finite and is not a certificate).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct I(pub(super) Interval);
impl I {
    pub(super) fn point(x: f64) -> Self {
        Self(Interval::point(x))
    }
    pub(super) fn raw(a: f64, b: f64) -> Self {
        Self(Interval::raw(a, b))
    }
    fn unknown() -> Self {
        Self(Interval::Uncertified)
    }
    pub(super) fn ends(self) -> Option<(f64, f64)> {
        Some((self.0.lo()?, self.0.hi()?))
    }
    pub(super) fn hull(self, rhs: Self) -> Self {
        Self(self.0.hull(rhs.0))
    }
    fn intersect(self, rhs: Self) -> Self {
        match (self.ends(), rhs.ends()) {
            (Some((a, b)), Some((c, d))) => Self::raw(a.max(c), b.min(d)),
            _ => Self::unknown(),
        }
    }
    pub(super) fn abs(self) -> Self {
        Self(self.0.abs_interval())
    }
    pub(super) fn positive(self) -> Self {
        self.ends()
            .map_or(Self::unknown(), |(a, b)| Self::raw(a.max(0.0), b.max(0.0)))
    }
    pub(super) fn sqrt(self) -> Self {
        Self(self.0.sqrt())
    }
    pub(super) fn sqr(self) -> Self {
        let a = self.abs();
        (a * a).positive()
    }
    fn min(self, rhs: Self) -> Self {
        match (self.ends(), rhs.ends()) {
            (Some((a, b)), Some((c, d))) => Self::raw(a.min(c), b.min(d)),
            _ => Self::unknown(),
        }
    }
    fn max(self, rhs: Self) -> Self {
        match (self.ends(), rhs.ends()) {
            (Some((a, b)), Some((c, d))) => Self::raw(a.max(c), b.max(d)),
            _ => Self::unknown(),
        }
    }
    fn neg(self) -> Self {
        self.ends()
            .map_or(Self::unknown(), |(a, b)| Self::raw(-b, -a))
    }
}
impl Add for I {
    type Output = Self;
    fn add(self, r: Self) -> Self {
        match (self.ends(), r.ends()) {
            (Some((a, b)), Some((c, d))) if (a + c).is_finite() && (b + d).is_finite() => {
                Self(self.0 + r.0)
            }
            _ => Self::unknown(),
        }
    }
}
impl Sub for I {
    type Output = Self;
    fn sub(self, r: Self) -> Self {
        match (self.ends(), r.ends()) {
            (Some((a, b)), Some((c, d))) if (a - d).is_finite() && (b - c).is_finite() => {
                Self(self.0 - r.0)
            }
            _ => Self::unknown(),
        }
    }
}
impl Mul for I {
    type Output = Self;
    fn mul(self, r: Self) -> Self {
        Self(self.0 * r.0)
    }
}
impl Div for I {
    type Output = Self;
    fn div(self, r: Self) -> Self {
        Self(self.0 / r.0)
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SaCvaBoundV16 {
    interval: I,
}
impl SaCvaBoundV16 {
    pub fn endpoints(self) -> Option<(f64, f64)> {
        self.interval.ends()
    }
    pub fn contains(self, x: f64) -> bool {
        self.interval.0.contains(x)
    }
    pub fn checked(lo: f64, hi: f64) -> ResultV16<Self> {
        let interval = I::raw(lo, hi);
        if interval.ends().is_none() {
            Err(invalid("invalid proof endpoints"))
        } else {
            Ok(Self { interval })
        }
    }
}

#[derive(Clone, Debug)]
struct UnitNumbers<T: Real> {
    mtm: T,
    cva: T,
    dva: T,
    market: T,
    sensitivities: Vec<T>,
}
#[derive(Clone, Debug)]
struct Numbers<T: Real> {
    units: Vec<UnitNumbers<T>>,
    hedge_sens: Vec<Vec<T>>,
    hedge_cost: Vec<T>,
    prices: Vec<T>,
    upgrade_cost: T,
    route_cost: T,
    unallocated_market: T,
}
#[derive(Clone, Copy, Debug)]
struct Financing {
    input: usize,
    output: usize,
    provider: usize,
    limit: u32,
    recognized_cash: f64,
}

#[derive(Clone, Copy, Debug, Default)]
struct PostingFactor {
    base: f64,
    /// Combined security and FX haircut to scale for an unmargined Basel set.
    ten_day: f64,
}

#[derive(Clone, Debug)]
struct Layout {
    unit_sets: Vec<usize>,
    ba_counterparties: Vec<Vec<usize>>,
    hedge_units: Vec<usize>,
    bundles: Vec<Vec<(usize, usize, f64)>>,
    transform: Option<Financing>,
    route: Option<(usize, usize)>,
    collateral_factors: Vec<Vec<PostingFactor>>,
    radices: [usize; 6],
    total: usize,
}

impl Layout {
    // CRE52.10 FAQ1 and CRE22.59. At a leaf each quantity has identical endpoints.
    fn posting_range(
        &self,
        c: &SaCvaCollateralContextV16,
        a: usize,
        s: usize,
        quantities: impl Iterator<Item = (f64, f64)>,
    ) -> (f64, f64) {
        let factor = self.collateral_factors[a][s];
        if factor.ten_day == 0. {
            return (factor.base, factor.base);
        }
        let terms = &c.assets[a].terms;
        let extra = f64::from(terms.minimum_holding_period_business_days - 1);
        let posted =
            |days: f64| factor.base + (factor.ten_day * ((days + extra) / 10.).sqrt()).min(1.);
        let empty = f64::from(terms.remargin_interval_business_days.min(250));
        let mut shortest = empty;
        let mut certain = None::<f64>;
        let mut possible = 0_f64;
        for (u, (lo, hi)) in quantities.enumerate() {
            // With integral lots, a rounded interval inside (-1, 1) permits only zero.
            if (lo > -1. && hi < 1.) || self.transform.is_some_and(|x| x.provider == u) {
                continue;
            }
            let days = c.units[u].maturity.min(1.) * 250.;
            if lo > 0. || hi < 0. {
                certain = Some(certain.map_or(days, |t| t.max(days)));
            }
            shortest = shortest.min(days);
            possible = possible.max(days);
        }
        if let Some(minimum) = certain {
            (posted(minimum), posted(possible))
        } else {
            // Any subset may remain live, including an empty netting set.
            (posted(shortest), posted(empty.max(possible)))
        }
    }
}

#[derive(Clone, Debug)]
pub struct PreparedSaCvaCollateralGridV16<const Q: usize> {
    spec: SaCvaCollateralBnbSpecV16<Q>,
    sa: PreparedSaCvaV16,
    layout: Layout,
    scalar: Numbers<f64>,
    jets: Numbers<Dual2<Q>>,
}
impl<const Q: usize> PreparedSaCvaCollateralGridV16<Q> {
    pub fn spec(&self) -> &SaCvaCollateralBnbSpecV16<Q> {
        &self.spec
    }
    pub fn context(&self) -> &SaCvaCollateralContextV16 {
        &self.spec.context
    }
    pub fn cardinality(&self) -> usize {
        self.layout.total
    }
}

/// CRE22 protection maturity, not asset tenor or derivative SA-CCR margin.
pub fn collateral_protection_factor_v16(
    method: SaCvaProtectionMethodV16,
    original: f64,
    residual: f64,
    exposure: f64,
) -> ResultV16<f64> {
    if [original, residual, exposure]
        .iter()
        .any(|x| !x.is_finite() || *x < 0.0)
        || residual > original
    {
        return Err(invalid("protection maturities"));
    }
    if method == SaCvaProtectionMethodV16::DerivativeMargin || residual >= exposure {
        return Ok(1.0);
    }
    if method == SaCvaProtectionMethodV16::Simple || original < 1.0 || residual <= 0.25 {
        return Ok(0.0);
    }
    let t = exposure.min(5.0);
    Ok((residual.min(t) - 0.25) / (t - 0.25))
}
fn locate<'a>(id: &str, ids: impl Iterator<Item = &'a str>) -> ResultV16<usize> {
    ids.enumerate()
        .find_map(|(i, x)| (x == id).then_some(i))
        .ok_or_else(|| invalid("unresolved immutable ID"))
}
fn unique<'a>(ids: impl Iterator<Item = &'a str>) -> ResultV16<()> {
    let mut seen = BTreeSet::new();
    if ids
        .into_iter()
        .any(|s| s.trim().is_empty() || !seen.insert(s))
    {
        Err(invalid("empty/duplicate ID"))
    } else {
        Ok(())
    }
}
fn finite_nonnegative(x: f64) -> bool {
    x.is_finite() && x >= 0.0
}
fn same_bits(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits()
}

fn states<const Q: usize>(c: &SaCvaCollateralContextV16) -> ResultV16<Vec<Dual2<Q>>> {
    let quotes: [f64; Q] = std::array::from_fn(|i| c.quotes[i].raw_value);
    let curves = if c.graph.calibration.curves.is_empty() {
        if c.graph.calibration.slots.len() != Q
            || c.graph
                .calibration
                .slots
                .iter()
                .any(|s| matches!(s, ConvertibleCurveQuoteSlotV14::Pillar { .. }))
        {
            return Err(invalid("empty scheduled graph with pillar helpers"));
        }
        ConvertibleCurveSetV14 {
            discount_and_projection: vec![],
            credit: vec![],
            external_quotes: quotes
                .iter()
                .enumerate()
                .map(|(i, q)| Dual2::variable(*q, i) / c.quotes[i].unit)
                .collect(),
        }
    } else {
        bootstrap_convertible_curve_quotes_v14(&c.graph.calibration, quotes, &c.graph.bootstrap)
            .map_err(financial)?
            .curves
    };
    for (i, slot) in c.graph.calibration.slots.iter().enumerate() {
        if let ConvertibleCurveQuoteSlotV14::Pillar { helper, .. } = slot {
            let r = scheduled_helper_residual_v16(
                &c.graph.calibration,
                helper,
                curves.external_quotes[i],
                &curves,
            )
            .map_err(financial)?;
            if !r.all_lanes_finite() || r.val.abs() > c.graph.bootstrap.residual_tolerance {
                return Err(invalid("completed scheduled residual"));
            }
        }
    }
    let mut states = Vec::<Dual2<Q>>::new();
    for node in &c.graph.states {
        let get = |i: usize| {
            states
                .get(i)
                .copied()
                .ok_or_else(|| invalid("non-triangular XCY graph"))
        };
        let v = match *node {
            SaCvaStateNodeV16::Quote { coordinate } => *curves
                .external_quotes
                .get(coordinate)
                .ok_or_else(|| invalid("quote node"))?,
            SaCvaStateNodeV16::Discount { curve, years } => {
                if !finite_nonnegative(years) {
                    return Err(invalid("discount time"));
                }
                curves
                    .discount_and_projection
                    .get(curve)
                    .ok_or_else(|| invalid("discount binding"))?
                    .discount_factor(years)
            }
            SaCvaStateNodeV16::Survival { curve, years } => {
                if !finite_nonnegative(years) {
                    return Err(invalid("survival time"));
                }
                curves
                    .credit
                    .get(curve)
                    .ok_or_else(|| invalid("credit binding"))?
                    .survival_probability(years)
            }
            SaCvaStateNodeV16::FxForward {
                spot,
                domestic,
                foreign,
                basis,
                years,
            } => {
                let (s, d, f, b) = (get(spot)?, get(domestic)?, get(foreign)?, get(basis)?);
                if !finite_nonnegative(years) || s.val <= 0.0 || d.val <= 0.0 || f.val <= 0.0 {
                    return Err(invalid("FX orientation/legs"));
                }
                s * f / d * (b * years).exp()
            }
            SaCvaStateNodeV16::ImpliedBasis {
                forward,
                spot,
                domestic,
                foreign,
                years,
            } => {
                let (f, s, d, df) = (get(forward)?, get(spot)?, get(domestic)?, get(foreign)?);
                if !years.is_finite()
                    || years <= 0.0
                    || [f.val, s.val, d.val, df.val].iter().any(|x| *x <= 0.0)
                {
                    return Err(invalid("basis legs"));
                }
                (f * d / (s * df)).ln() / years
            }
        };
        if !v.all_lanes_finite() {
            return Err(invalid("nonfinite XCY state"));
        }
        states.push(v);
    }
    Ok(states)
}
fn numbers<T: Real>(c: &SaCvaCollateralContextV16, states: &[T]) -> ResultV16<Numbers<T>> {
    let sens = |values: &[(String, SaCvaAnalyticValueV16)], hedge: Option<&SaCvaHedgeV16>| {
        unique(values.iter().map(|x| x.0.as_str()))?;
        let mut out = vec![T::zero(); c.sa_cva.factors.len()];
        for (id, v) in values {
            let k = locate(id, c.sa_cva.factors.iter().map(|f| f.factor_id.as_str()))?;
            out[k] = v.evaluate(states)?;
            if let Some(h) = hedge
                && !h.allows_sensitivity(c.sa_cva.factors[k].risk_class)
                && v.0.iter().any(|term| term.coefficient != 0.)
            {
                return Err(financial(SaCvaErrorV16::InvalidHedge(h.trade_id.clone())));
            }
        }
        Ok(out)
    };
    let units = c
        .units
        .iter()
        .map(|u| {
            Ok(UnitNumbers {
                mtm: u.mtm.evaluate(states)?,
                cva: u.accounting_cva.evaluate(states)?,
                dva: u.accounting_dva.evaluate(states)?,
                market: u.market_rwa.evaluate(states)?,
                sensitivities: sens(&u.sensitivities, None)?,
            })
        })
        .collect::<ResultV16<Vec<_>>>()?;
    if units.iter().any(|u| {
        [u.cva.val(), u.dva.val(), u.market.val()]
            .iter()
            .any(|x| !finite_nonnegative(*x))
    }) {
        return Err(invalid("negative CVA/DVA/market primitive"));
    }
    let prices = c
        .assets
        .iter()
        .map(|a| a.price_reporting.evaluate(states))
        .collect::<ResultV16<Vec<_>>>()?;
    if prices.iter().any(|p| p.val() <= 0.0) {
        return Err(invalid("collateral price"));
    }
    let unallocated_market = c.economics.unallocated_market_rwa.evaluate(states)?;
    if unallocated_market.val() < 0.0 {
        return Err(invalid("negative standalone market RWA"));
    }
    Ok(Numbers {
        units,
        unallocated_market,
        hedge_sens: c
            .hedges
            .iter()
            .zip(&c.sa_cva.hedges)
            .map(|(h, designation)| sens(&h.sensitivities, Some(designation)))
            .collect::<ResultV16<_>>()?,
        hedge_cost: c
            .hedges
            .iter()
            .map(|h| h.execution_pv_per_lot.evaluate(states))
            .collect::<ResultV16<_>>()?,
        prices,
        upgrade_cost: c
            .transformation
            .as_ref()
            .map_or(Ok(T::zero()), |t| t.funding_and_fee_pv.evaluate(states))?,
        route_cost: c
            .novation
            .as_ref()
            .map_or(Ok(T::zero()), |t| t.execution_pv_per_lot.evaluate(states))?,
    })
}
impl<const Q: usize> Numbers<Dual2<Q>> {
    fn primals(&self) -> Numbers<f64> {
        Numbers {
            unallocated_market: self.unallocated_market.val,
            units: self
                .units
                .iter()
                .map(|u| UnitNumbers {
                    mtm: u.mtm.val,
                    cva: u.cva.val,
                    dva: u.dva.val,
                    market: u.market.val,
                    sensitivities: u.sensitivities.iter().map(|x| x.val).collect(),
                })
                .collect(),
            hedge_sens: self
                .hedge_sens
                .iter()
                .map(|v| v.iter().map(|x| x.val).collect())
                .collect(),
            hedge_cost: self.hedge_cost.iter().map(|x| x.val).collect(),
            prices: self.prices.iter().map(|x| x.val).collect(),
            upgrade_cost: self.upgrade_cost.val,
            route_cost: self.route_cost.val,
        }
    }
}

fn prepare_layout<const Q: usize>(
    c: &SaCvaCollateralContextV16,
) -> ResultV16<(PreparedSaCvaV16, Layout)> {
    let e = &c.economics;
    if e.repriced_curvature {
        return Err(SaCvaCollateralErrorV16::UnsupportedDerivativeOrder);
    }
    if Q == 0
        || c.quotes.len() != Q
        || c.graph.calibration.as_of != c.as_of
        || c.graph.calibration.quote_ids.len() != Q
        || c.graph.calibration.quote_units.len() != Q
        || c.graph.curve_currencies.len() != c.graph.calibration.curves.len()
        || c.parameter_version != SA_CVA_PARAMETER_VERSION_V16
        || c.reporting_currency != c.sa_cva.reporting_currency
        || c.scenario_tag.is_empty()
        || e.im_version.is_empty()
    {
        return Err(invalid("registry/context dimensions"));
    }
    unique(c.quotes.iter().map(|q| q.id.as_str()))?;
    unique(c.legal_sets.iter().map(|s| s.id.as_str()))?;
    unique(c.units.iter().map(|s| s.id.as_str()))?;
    unique(c.assets.iter().map(|s| s.id.as_str()))?;
    for (i, q) in c.quotes.iter().enumerate() {
        if !q.raw_value.is_finite()
            || !q.unit.is_finite()
            || q.unit <= 0.0
            || !q.display_bump.is_finite()
            || q.display_bump <= 0.0
            || q.id != c.graph.calibration.quote_ids[i]
            || !same_bits(q.unit, c.graph.calibration.quote_units[i])
        {
            return Err(invalid("raw quote registry"));
        }
    }
    if [
        e.capital_ratio,
        e.discounted_hurdle_annuity,
        e.funding_annuity,
        e.im_funding_annuity,
        e.capital_cap,
        e.im_cap,
    ]
    .iter()
    .any(|x| !finite_nonnegative(*x))
    {
        return Err(invalid("economic assumptions/caps"));
    }
    for (i, block) in c.graph.calibration.curves.iter().enumerate() {
        let currency = &c.graph.curve_currencies[i];
        if currency.len() != 3 || !currency.bytes().all(|b| b.is_ascii_uppercase()) {
            return Err(invalid("native curve currency"));
        }
        if let ConvertibleCurveRoleV14::Credit { discount_curve, .. } = block.role
            && c.graph.curve_currencies.get(discount_curve) != Some(currency)
        {
            return Err(invalid("credit/discount currency binding"));
        }
    }
    let sa = prepare_sa_cva_v16(&c.sa_cva).map_err(financial)?;
    if c.hedges.len() != c.sa_cva.hedges.len()
        || (!c.hedges.is_empty() && c.hedges.len() != 3)
        || e.im_model.factors().len() != c.sa_cva.factors.len()
        || e.im_model
            .factors()
            .iter()
            .zip(&c.sa_cva.factors)
            .any(|(a, b)| a.id != b.factor_id)
    {
        return Err(invalid("hedge/IM registry"));
    }
    let mut ba_counterparties = Vec::<Vec<usize>>::new();
    let mut counterparty_index = BTreeMap::new();
    for (i, s) in c.legal_sets.iter().enumerate() {
        if s.counterparty.is_empty()
            || s.own_party.is_empty()
            || s.governing_agreement.is_empty()
            || s.currency.len() != 3
            || [
                s.ccr_risk_weight,
                s.maturity,
                s.mpor_years,
                s.threshold,
                s.mta,
                s.collateral_cap,
            ]
            .iter()
            .any(|x| !finite_nonnegative(*x))
            || !s.nica.is_finite()
            || (s.margined && s.mpor_years < 0.04)
        {
            return Err(invalid("legal CSA terms"));
        }
        let cp = *counterparty_index
            .entry(&s.counterparty)
            .or_insert_with(|| {
                ba_counterparties.push(Vec::new());
                ba_counterparties.len() - 1
            });
        ba_counterparties[cp].push(i);
    }
    let unit_sets = c
        .units
        .iter()
        .map(|u| locate(&u.legal_set, c.legal_sets.iter().map(|s| s.id.as_str())))
        .collect::<ResultV16<Vec<_>>>()?;
    for u in &c.units {
        if !u.face.is_finite() || u.face <= 0.0 || !finite_nonnegative(u.maturity) {
            return Err(invalid("trade face/maturity"));
        }
    }
    let hedge_units = c
        .hedges
        .iter()
        .enumerate()
        .map(|(i, h)| {
            if h.trade_id != c.sa_cva.hedges[i].trade_id {
                return Err(invalid("whole hedge identity"));
            }
            if let Some(index) = &h.index {
                resolve_sa_cva_index_mapping_v16(index).map_err(financial)?;
            }
            let j = locate(&h.provider_unit, c.units.iter().map(|u| u.id.as_str()))?;
            if c.units[j].lots != 0 {
                return Err(invalid("hedge provider template must start empty"));
            }
            Ok(j)
        })
        .collect::<ResultV16<Vec<_>>>()?;
    unique(c.hedges.iter().map(|h| h.provider_unit.as_str()))?;
    let haircuts = |asset: &SaCvaCollateralAssetV16, set: &SaCvaLegalSetV16| {
        let mut terms = asset.terms.clone();
        terms.exposure_currency = set.currency.clone();
        supervisory_collateral_haircuts_v16(e.collateral_profile, &terms).map_err(financial)
    };
    let mut factors = vec![vec![PostingFactor::default(); c.legal_sets.len()]; c.assets.len()];
    for (a, asset) in c.assets.iter().enumerate() {
        if asset.owner.is_empty()
            || asset.custodian.is_empty()
            || !finite_nonnegative(asset.inventory)
            || !finite_nonnegative(asset.encumbered)
            || asset.encumbered > asset.inventory
            || !finite_nonnegative(asset.protection_original_years)
            || !finite_nonnegative(asset.protection_residual_years)
            || asset.protection_residual_years > asset.protection_original_years
            || asset
                .termination_years
                .is_some_and(|t| !finite_nonnegative(t))
        {
            return Err(invalid(
                "inventory ownership, encumbrance or protection maturity",
            ));
        }
        unique(asset.eligible_sets.iter().map(String::as_str))?;
        for id in &asset.eligible_sets {
            locate(id, c.legal_sets.iter().map(|s| s.id.as_str()))?;
        }
        for (s, set) in c.legal_sets.iter().enumerate() {
            let haircut = haircuts(asset, set)?;
            let residual = asset
                .termination_years
                .unwrap_or(asset.protection_residual_years)
                .min(asset.protection_residual_years);
            let maturity = collateral_protection_factor_v16(
                asset.protection_method,
                asset.protection_original_years,
                residual,
                set.maturity,
            )?;
            let eligible = asset.owner == set.own_party
                && haircut.eligible
                && maturity > 0.
                && asset.eligible_sets.contains(&set.id)
                && (e.collateral_profile != CollateralProfileV16::NfraOrder4_2023
                    || asset.nfra_annex7_eligible);
            if !eligible {
                continue;
            }
            let derivative = asset.protection_method == SaCvaProtectionMethodV16::DerivativeMargin;
            let factor = &mut factors[a][s];
            if derivative
                && !set.margined
                && e.collateral_profile == CollateralProfileV16::BaselIII2023
            {
                let terms = CollateralTermsV16 {
                    exposure_currency: set.currency.clone(),
                    remargin_interval_business_days: 1,
                    minimum_holding_period_business_days: 10,
                    ..asset.terms.clone()
                };
                let base = supervisory_collateral_haircuts_v16(e.collateral_profile, &terms)
                    .map_err(financial)?;
                factor.base = 1.;
                factor.ten_day = base.h_c + base.h_fx;
            } else {
                if haircut.h_c + haircut.h_fx > 1.0 {
                    return Err(invalid("collateral haircut exceeds the supported range"));
                }
                // CRE52.11 and CRE22.40 increase the exposure of the party posting assets.
                factor.base = 1. + haircut.h_c + if derivative { haircut.h_fx } else { 0. };
            }
        }
    }
    let d = &c.domain;
    for choices in [&d.single_name_lots, &d.index_lots, &d.market_lots] {
        let mut seen = BTreeSet::new();
        for &x in choices {
            if x.unsigned_abs() > u32::MAX as u64 || !seen.insert(x) {
                return Err(invalid("duplicate/oversized hedge choice"));
            }
        }
    }
    if c.hedges.is_empty()
        && [&d.single_name_lots, &d.index_lots, &d.market_lots]
            .iter()
            .any(|v| v.iter().any(|x| *x != 0))
    {
        return Err(invalid("missing hedge templates"));
    }
    for choices in [&d.upgrade_units, &d.novation_lots] {
        let mut seen = BTreeSet::new();
        if choices.iter().any(|x| !seen.insert(x)) {
            return Err(invalid("duplicate integer choice"));
        }
    }
    let mut economic_bundles = BTreeSet::new();
    let mut bundles = Vec::new();
    for b in &d.collateral_bundles {
        let mut resolved = Vec::new();
        let mut seen = BTreeSet::new();
        for a in b {
            let ai = locate(&a.asset, c.assets.iter().map(|s| s.id.as_str()))?;
            let si = locate(&a.legal_set, c.legal_sets.iter().map(|s| s.id.as_str()))?;
            if !finite_nonnegative(a.units) || !seen.insert((ai, si)) {
                return Err(invalid("allocation units/duplicates"));
            }
            resolved.push((ai, si, a.units));
        }
        let mut key: Vec<_> = resolved
            .iter()
            .filter(|x| x.2 != 0.0)
            .map(|(a, s, n)| (*a, *s, n.to_bits()))
            .collect();
        key.sort_unstable();
        if !economic_bundles.insert(key) {
            return Err(invalid("duplicate economic collateral bundle"));
        }
        bundles.push(resolved);
    }
    if bundles.is_empty() {
        bundles.push(vec![]);
    }
    let transform = if let Some(t) = &c.transformation {
        if t.method != SaCvaProtectionMethodV16::ComprehensiveSft
            || !t.haircut_floor_supported
            || !t.financing_principal.is_finite()
            || t.financing_principal <= 0.0
            || !t.input_per_unit.is_finite()
            || t.input_per_unit <= 0.0
            || !t.output_per_unit.is_finite()
            || t.output_per_unit <= 0.0
        {
            return Err(invalid("unsupported financed SFT transformation"));
        }
        let input = locate(&t.input_asset, c.assets.iter().map(|a| a.id.as_str()))?;
        let output = locate(&t.output_asset, c.assets.iter().map(|a| a.id.as_str()))?;
        let provider = locate(&t.provider_unit, c.units.iter().map(|u| u.id.as_str()))?;
        if input == output
            || hedge_units.contains(&provider)
            || c.units[provider].lots != 0
            || c.assets[input].segregated
            || !c.assets[input].reusable
        {
            return Err(invalid("transformation pledge/reuse"));
        }
        let s = unit_sets[provider];
        let limit = if factors[input][s].base > 0.
            && c.assets[input].protection_method == t.method
            && c.assets[output].owner == c.legal_sets[s].own_party
        {
            t.max_units
        } else {
            0
        };
        // CRE22.43/46 applies a currency mismatch to the collateral received.
        // The desk borrows cash and delivers the securities.
        let fx = haircuts(&c.assets[input], &c.legal_sets[s])?.h_fx;
        Some(Financing {
            input,
            output,
            provider,
            limit,
            recognized_cash: t.financing_principal * (1. - fx),
        })
    } else {
        if d.upgrade_units.iter().any(|x| *x != 0) {
            return Err(invalid("missing transformation"));
        }
        None
    };
    let route = if let Some(r) = &c.novation {
        let u = locate(&r.unit, c.units.iter().map(|u| u.id.as_str()))?;
        let s = locate(&r.destination, c.legal_sets.iter().map(|s| s.id.as_str()))?;
        if s == unit_sets[u]
            || hedge_units.contains(&u)
            || transform.is_some_and(|x| x.provider == u)
        {
            return Err(invalid("novation template/source"));
        }
        Some((u, s))
    } else {
        if d.novation_lots.iter().any(|x| *x != 0) {
            return Err(invalid("missing novation"));
        }
        None
    };
    let radices = [
        d.single_name_lots.len().max(1),
        d.index_lots.len().max(1),
        d.market_lots.len().max(1),
        bundles.len(),
        d.upgrade_units.len().max(1),
        d.novation_lots.len().max(1),
    ];
    let total = radices
        .iter()
        .try_fold(1usize, |a, b| a.checked_mul(*b))
        .ok_or_else(|| invalid("grid cardinality overflow"))?;
    Ok((
        sa,
        Layout {
            unit_sets,
            ba_counterparties,
            hedge_units,
            bundles,
            transform,
            route,
            collateral_factors: factors,
            radices,
            total,
        },
    ))
}

pub fn prepare_sa_cva_collateral_grid_v16<const Q: usize>(
    spec: &SaCvaCollateralBnbSpecV16<Q>,
) -> ResultV16<PreparedSaCvaCollateralGridV16<Q>> {
    prepare_grid(&spec.context)
}

fn prepare_grid<const Q: usize>(
    c: &SaCvaCollateralContextV16,
) -> ResultV16<PreparedSaCvaCollateralGridV16<Q>> {
    let (sa, layout) = prepare_layout::<Q>(c)?;
    let values = states::<Q>(c)?;
    let jets = numbers(c, &values)?;
    let scalar = jets.primals();
    let prepared = PreparedSaCvaCollateralGridV16 {
        spec: SaCvaCollateralBnbSpecV16 { context: c.clone() },
        sa,
        layout,
        scalar,
        jets,
    };
    // Validate explicit-time contracts once, including inactive route/provider templates.
    let mut w = Workspace::<f64>::new(&prepared);
    for s in &mut w.sets {
        for t in &mut s.trades {
            t.notional = 1.0;
        }
        try_compute_sa_ccr_ead_v16(s).map_err(financial)?;
    }
    Ok(prepared)
}

#[derive(Clone, Debug, PartialEq)]
pub struct SaCvaDecisionV16 {
    pub rank: usize,
    pub indices: [usize; 6],
    pub hedge_lots: [i64; 3],
    pub upgrade_units: u32,
    pub novation_lots: u32,
    pub transformed_gross_units: f64,
    pub novated_gross_face: f64,
    pub hedge_gross_turnover: f64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct SaCvaLegalNumbersV16 {
    pub id: String,
    pub rc: f64,
    pub addon: f64,
    pub multiplier: f64,
    pub pfe: f64,
    pub ead: f64,
    pub ccr_rwa: f64,
    pub sft_exposure: f64,
    /// Nonnegative haircut-adjusted amount posted by the desk, excluding NICA.
    pub collateral: f64,
    /// Position quantities including the sign of each provider hedge.
    pub lots: Vec<f64>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct SaCvaAttributionV16 {
    pub legal_set: Option<String>,
    pub required_capital: f64,
    pub kva: f64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct SaCvaCollateralWinnerV16<const Q: usize> {
    pub decision: SaCvaDecisionV16,
    pub outputs: [Dual2<Q>; 15],
    pub legal_sets: Vec<SaCvaLegalNumbersV16>,
    pub remaining_inventory: Vec<f64>,
    pub pledged_inventory: Vec<f64>,
    pub sa_buckets: Vec<SaCvaBucketNumbersV16<f64>>,
    pub sa_delta_by_class: [f64; 6],
    pub sa_vega_by_class: [f64; 6],
    pub attribution: Vec<SaCvaAttributionV16>,
    pub unallocated_market: SaCvaAttributionV16,
    pub non_differentiable: bool,
    pub decision_tie: bool,
}
#[derive(Clone, Debug, PartialEq)]
pub struct SaCvaCollateralReportV16<const Q: usize> {
    pub context: SaCvaCollateralContextV16,
    pub model_scope: String,
    pub proof_scope: &'static str,
    pub full_cardinality: usize,
    pub searched_prefix: usize,
    pub priced_leaves: usize,
    pub pruned_leaves: usize,
    pub uncertified_nodes: usize,
    pub status: SaCvaCollateralSearchStatusV16,
    pub winner: Option<SaCvaCollateralWinnerV16<Q>>,
    pub search_domain_lower_bound: Option<f64>,
    pub incumbent_enclosure: Option<SaCvaBoundV16>,
}
struct Workspace<T: Real> {
    outputs: Box<[T; 15]>,
    sets: Vec<SaCcrNettingSet<T>>,
    quantities: Vec<Vec<f64>>,
    remaining: Vec<f64>,
    pledged: Vec<f64>,
    cva: Vec<T>,
    hedges: Vec<T>,
    im: Vec<T>,
    ba: BaCvaPortfolioSpec<T>,
    sa: SaCvaWorkspaceV16<T>,
    rows: Vec<SaCvaLegalNumbersV16>,
}
impl<T: Real> Workspace<T> {
    fn new<const Q: usize>(p: &PreparedSaCvaCollateralGridV16<Q>) -> Self {
        let c = p.context();
        let sets = c
            .legal_sets
            .iter()
            .map(|s| SaCcrNettingSet {
                trades: c
                    .units
                    .iter()
                    .map(|u| SaCcrTrade {
                        mtm: T::zero(),
                        notional: T::zero(),
                        maturity: u.maturity,
                        asset_class: u.asset_class.clone(),
                        is_long_primary: u.is_long,
                        option_spec: u.option.map(|o| SaCcrOptionSpec {
                            underlying_price: T::from_f64(o.underlying_price),
                            strike: T::from_f64(o.strike),
                            expiry: o.expiry,
                            supervisory_vol: o.supervisory_vol,
                            shift: o.shift,
                            is_call: o.is_call,
                            is_bought: o.is_bought,
                        }),
                    })
                    .collect(),
                collateral: T::zero(),
                is_margined: s.margined,
                threshold: T::from_f64(s.threshold),
                mta: T::from_f64(s.mta),
                nica: T::from_f64(s.nica),
                mpor_years: s.mpor_years,
            })
            .collect();
        let ba = BaCvaPortfolioSpec {
            counterparties: c
                .legal_sets
                .iter()
                .map(|s| BaCvaCounterpartySpec {
                    risk_weight: T::from_f64(ba_cva_risk_weight_v16(
                        c.economics.profile,
                        s.ba_sector,
                        s.quality,
                    )),
                    effective_maturity: T::from_f64(s.maturity),
                    ead: T::zero(),
                    single_name_hedges: vec![],
                })
                .collect(),
            index_hedges: vec![],
            hurdle_rate: T::zero(),
            risk_free_rate: T::zero(),
        };
        Self {
            outputs: vec![T::zero(); 15]
                .into_boxed_slice()
                .try_into()
                .expect("fixed output length"),
            sets,
            ba,
            quantities: vec![vec![0.0; c.units.len()]; c.legal_sets.len()],
            remaining: vec![0.0; c.assets.len()],
            pledged: vec![0.0; c.assets.len()],
            cva: vec![T::zero(); c.sa_cva.factors.len()],
            hedges: vec![T::zero(); c.hedges.len() * c.sa_cva.factors.len()],
            im: vec![T::zero(); c.sa_cva.factors.len()],
            sa: SaCvaWorkspaceV16::new(&p.sa),
            rows: Vec::new(),
        }
    }
}
fn decode(c: &SaCvaCollateralContextV16, l: &Layout, rank: usize) -> SaCvaDecisionV16 {
    let mut rem = rank;
    let mut indices = [0; 6];
    for i in (0..6).rev() {
        indices[i] = rem % l.radices[i];
        rem /= l.radices[i];
    }
    let d = &c.domain;
    let hedge_lots = std::array::from_fn(|i| {
        [&d.single_name_lots, &d.index_lots, &d.market_lots][i]
            .get(indices[i])
            .copied()
            .unwrap_or(0)
    });
    let upgrade_units = d.upgrade_units.get(indices[4]).copied().unwrap_or(0);
    let novation_lots = d.novation_lots.get(indices[5]).copied().unwrap_or(0);
    SaCvaDecisionV16 {
        rank,
        indices,
        hedge_lots,
        upgrade_units,
        novation_lots,
        transformed_gross_units: f64::from(upgrade_units)
            * c.transformation
                .as_ref()
                .map_or(0.0, |t| t.input_per_unit + t.output_per_unit),
        novated_gross_face: f64::from(novation_lots)
            * l.route.map_or(0.0, |(u, _)| c.units[u].face),
        hedge_gross_turnover: hedge_lots
            .iter()
            .enumerate()
            .map(|(i, x)| {
                x.unsigned_abs() as f64 * l.hedge_units.get(i).map_or(0.0, |u| c.units[*u].face)
            })
            .sum(),
    }
}
fn legal_state(
    c: &SaCvaCollateralContextV16,
    l: &Layout,
    d: &SaCvaDecisionV16,
    quantities: &mut [Vec<f64>],
    remaining: &mut [f64],
    pledged: &mut [f64],
) -> bool {
    for q in &mut *quantities {
        q.fill(0.0);
    }
    for (i, u) in c.units.iter().enumerate() {
        quantities[l.unit_sets[i]][i] = f64::from(u.lots);
    }
    for (i, &u) in l.hedge_units.iter().enumerate() {
        quantities[l.unit_sets[u]][u] = d.hedge_lots[i] as f64;
    }
    for (i, a) in c.assets.iter().enumerate() {
        remaining[i] = a.inventory - a.encumbered;
        pledged[i] = 0.0;
    }
    let mut exchange = None;
    if let Some(Financing {
        input,
        output,
        provider,
        limit,
        ..
    }) = l.transform
    {
        let t = c.transformation.as_ref().unwrap();
        if d.upgrade_units > limit {
            return false;
        }
        let n = f64::from(d.upgrade_units);
        let pledge = n * t.input_per_unit;
        let received = n * t.output_per_unit;
        exchange = Some([(input, -pledge), (output, received)]);
        remaining[input] -= pledge;
        pledged[input] += pledge;
        remaining[output] += received;
        quantities[l.unit_sets[provider]][provider] = n;
    }
    if let Some((unit, dest)) = l.route {
        let r = c.novation.as_ref().unwrap();
        if d.novation_lots > r.max_lots
            || d.novation_lots > c.units[unit].lots
            || (!r.consent && d.novation_lots != 0)
        {
            return false;
        }
        quantities[l.unit_sets[unit]][unit] -= f64::from(d.novation_lots);
        quantities[dest][unit] += f64::from(d.novation_lots);
    }
    let bundle = &l.bundles[d.indices[3]];
    for &(a, s, n) in bundle {
        if n > 0.0
            && (l.collateral_factors[a][s].base == 0.0
                || c.assets[a].protection_method != SaCvaProtectionMethodV16::DerivativeMargin)
        {
            return false;
        }
        remaining[a] -= n;
        pledged[a] += n;
    }
    // At an inventory boundary a rounded subtraction can lose either a
    // pledge or a receipt. Resolve the sign from the original unit flows.
    let roundoff = 4. * f64::EPSILON * (bundle.len() + 3) as f64;
    for (i, left) in remaining.iter_mut().enumerate() {
        let a = &c.assets[i];
        if pledged[i] == 0. || left.abs() > roundoff * a.inventory.max(pledged[i]) {
            continue;
        }
        let flows = [a.inventory, -a.encumbered]
            .into_iter()
            .chain(
                exchange
                    .into_iter()
                    .flatten()
                    .filter_map(|(j, x)| (i == j).then_some(x)),
            )
            .chain(
                bundle
                    .iter()
                    .filter_map(|&(j, _, x)| (i == j).then_some(-x)),
            );
        *left = ql_xva::simm::exact_dot(flows.map(|x| (x, 1.)));
    }
    remaining.iter().all(|x| x.is_finite() && *x >= 0.0) && pledged.iter().all(|x| x.is_finite())
}
struct Leaf {
    delta_by_class: [f64; 6],
    vega_by_class: [f64; 6],
    nondiff: bool,
}
// Preserve the rounded leaf on ordinary inputs. Products of signed lots
// need a single wide reduction when a hedge nearly cancels a position.
fn net_sensitivity<T: Real>(terms: impl Iterator<Item = (T, f64)> + Clone) -> T {
    let mut sum = OrderedRiskSum::default();
    let mut peak = 0_f64;
    for (x, lots) in terms.clone() {
        let term = x * lots;
        peak = peak.max(term.val().abs());
        sum.add(term);
    }
    let value = sum.value();
    if value.all_lanes_finite() && (peak == 0. || value.val().abs() > f64::EPSILON.sqrt() * peak) {
        return value;
    }
    let terms: Vec<_> = terms
        .map(|(x, lots)| (ScaledJetCoeff::from_f64(lots), [x]))
        .collect();
    T::sum_products(&terms)
}

fn margin_values<T: SensitivityImScalar, const Q: usize>(
    p: &PreparedSaCvaCollateralGridV16<Q>,
    n: &Numbers<T>,
    d: &SaCvaDecisionV16,
    w: &mut Workspace<T>,
    s: usize,
) -> ResultV16<(T, T, bool)> {
    let c = p.context();
    let e = &c.economics;
    let mut sft = T::zero();
    let mut sft_kink = false;
    for (u, unit) in c.units.iter().enumerate() {
        let lots = w.quantities[s][u];
        let numbers = &n.units[u];
        let trade = &mut w.sets[s].trades[u];
        trade.mtm = numbers.mtm * lots;
        trade.notional = T::from_f64(unit.face * lots.abs());
        trade.is_long_primary = unit.is_long ^ (lots < 0.);
        if let (Some(option), Some(template)) = (&mut trade.option_spec, &unit.option) {
            option.is_bought = template.is_bought ^ (lots < 0.);
        }
        if let Some(loan) = p.layout.transform.filter(|x| x.provider == u) {
            trade.mtm = T::zero();
            trade.notional = T::zero();
            if lots > 0.0 {
                let a = loan.input;
                let t = c.transformation.as_ref().unwrap();
                let gap = n.prices[a]
                    * (t.input_per_unit * lots)
                    * p.layout.collateral_factors[a][s].base
                    - T::from_f64(loan.recognized_cash * lots);
                sft_kink = gap.val() == 0.;
                sft = gap.max_val(T::zero());
            }
        }
    }
    for (k, sens) in w.im.iter_mut().enumerate() {
        let units = n
            .units
            .iter()
            .zip(&w.quantities[s])
            .map(|(u, &lots)| (u.sensitivities[k], lots));
        let hedges = p
            .layout
            .hedge_units
            .iter()
            .enumerate()
            .filter(|(_, u)| p.layout.unit_sets[**u] == s)
            .map(|(h, _)| (n.hedge_sens[h][k], -(d.hedge_lots[h] as f64)));
        *sens = net_sensitivity(units.chain(hedges));
    }
    let im = match e.im_model.evaluate_netted(&w.im) {
        Ok(im) => im,
        Err(error) => return Err(financial(error)),
    };
    Ok((
        sft,
        im.margin,
        sft_kink || im.status == SensitivityImStatus::AtKink,
    ))
}

// Keep large checked CCR/IM reports out of the SA replay's debug stack frame.
fn legal_values<T: SensitivityImScalar, const Q: usize>(
    p: &PreparedSaCvaCollateralGridV16<Q>,
    n: &Numbers<T>,
    d: &SaCvaDecisionV16,
    w: &mut Workspace<T>,
    materialize: bool,
) -> ResultV16<Option<bool>> {
    let c = p.context();
    let e = &c.economics;
    let [mut rc_total, mut rwa_total, mut im_total] =
        std::array::from_fn(|_| OrderedRiskSum::default());
    let mut nondiff = false;
    let bundle = &p.layout.bundles[d.indices[3]];
    for (s, set) in c.legal_sets.iter().enumerate() {
        let mut posted = OrderedRiskSum::default();
        for &(a, _, units) in bundle.iter().filter(|(_, si, _)| *si == s) {
            let (factor, _) =
                p.layout
                    .posting_range(c, a, s, w.quantities[s].iter().map(|&q| (q, q)));
            posted.add(n.prices[a] * units * factor);
        }
        let posted = posted.uncompensated_value();
        if posted.val() > set.collateral_cap {
            return Ok(None);
        }
        w.sets[s].collateral = T::from_f64(set.nica) - posted;
        let (sft, im, im_nondiff) = margin_values(p, n, d, w, s)?;
        im_total.add(im);
        nondiff |= im_nondiff;
        let ccr = match try_compute_sa_ccr_ead_v16(&w.sets[s]) {
            Ok(ccr) => ccr,
            Err(error) => return Err(financial(error)),
        };
        let r = &ccr.report;
        nondiff |= ccr.non_differentiable;
        if !(0.05..=1.0).contains(&r.multiplier.val()) {
            return Err(invalid("SA-CCR multiplier range"));
        }
        let rwa = (r.ead + sft) * set.ccr_risk_weight;
        rwa_total.add(rwa);
        rc_total.add(r.rc);
        w.ba.counterparties[s].ead = r.ead + sft;
        if materialize {
            w.rows.push(SaCvaLegalNumbersV16 {
                id: set.id.clone(),
                rc: r.rc.val(),
                addon: r.add_on_aggregate.val(),
                multiplier: r.multiplier.val(),
                pfe: r.pfe.val(),
                ead: r.ead.val(),
                ccr_rwa: rwa.val(),
                sft_exposure: sft.val(),
                collateral: posted.val(),
                lots: w.quantities[s].clone(),
            });
        }
    }
    w.outputs[2] = rc_total.uncompensated_value() * e.funding_annuity;
    w.outputs[4] = rwa_total.uncompensated_value();
    w.outputs[10] = im_total.uncompensated_value();
    Ok(Some(nondiff))
}

fn sa_values<T: Real>(p: &PreparedSaCvaV16, w: &mut Workspace<T>) -> ResultV16<Leaf> {
    let sa = match try_evaluate_sa_cva_v16(
        p,
        SaCvaInputV16 {
            cva: &w.cva,
            hedges: &w.hedges,
        },
        &mut w.sa,
    ) {
        Ok(sa) => sa,
        Err(error) => return Err(financial(error)),
    };
    w.outputs[5] = sa.total;
    w.outputs[7] = sa.rwa;
    Ok(Leaf {
        delta_by_class: std::array::from_fn(|i| sa.delta_by_class[i].val()),
        vega_by_class: std::array::from_fn(|i| sa.vega_by_class[i].val()),
        nondiff: sa.non_differentiable,
    })
}

fn book_values<T: Real, const Q: usize>(
    p: &PreparedSaCvaCollateralGridV16<Q>,
    n: &Numbers<T>,
    d: &SaCvaDecisionV16,
    w: &mut Workspace<T>,
) {
    let c = p.context();
    let out = &mut w.outputs;
    let [mut cva, mut dva, mut market, mut fees] =
        std::array::from_fn(|_| OrderedRiskSum::default());
    market.add(n.unallocated_market);
    // Same-counterparty novation conserves these source-order whole-book primitives.
    let position = |u: usize| {
        let hedge = p.layout.hedge_units.iter().position(|i| *i == u);
        let lots = if let Some(h) = hedge {
            d.hedge_lots[h] as f64
        } else if p.layout.transform.is_some_and(|x| x.provider == u) {
            f64::from(d.upgrade_units)
        } else {
            f64::from(c.units[u].lots)
        };
        (hedge, lots)
    };
    for (u, values) in n.units.iter().enumerate() {
        let (hedge, lots) = position(u);
        let gross = lots.abs();
        cva.add(values.cva * gross);
        dva.add(values.dva * gross);
        if !hedge.is_some_and(|h| {
            c.sa_cva.hedges[h].recognition == SaCvaHedgeRecognitionV16::EligibleExternalWhole
        }) {
            market.add(values.market * gross);
        }
    }
    for (k, sens) in w.cva.iter_mut().enumerate() {
        *sens = net_sensitivity(
            n.units
                .iter()
                .enumerate()
                .map(|(i, u)| (u.sensitivities[k], position(i).1)),
        );
    }
    for (h, values) in n.hedge_sens.iter().enumerate() {
        for (k, &v) in values.iter().enumerate() {
            w.hedges[h * w.cva.len() + k] = v * (d.hedge_lots[h] as f64);
        }
        fees.add(n.hedge_cost[h] * (d.hedge_lots[h].unsigned_abs() as f64));
    }
    out[0] = cva.value();
    out[1] = dva.value();
    out[8] = market.value();
    out[12] = fees.value();
}

// Keep the objective's caller-order cash while contracting offsetting risks.
fn sum_components<T: Real>(terms: impl IntoIterator<Item = T>) -> T {
    let mut total = OrderedRiskSum::default();
    for x in terms {
        total.add(x);
    }
    total.uncompensated_value()
}

fn finish_values<T: Real, const Q: usize>(
    p: &PreparedSaCvaCollateralGridV16<Q>,
    n: &Numbers<T>,
    d: &SaCvaDecisionV16,
    w: &mut Workspace<T>,
) -> ResultV16<bool> {
    let e = &p.context().economics;
    let out = &mut w.outputs;
    let ba = try_compute_ba_cva_capital(&w.ba).map_err(financial)?.report;
    // MAR50.14–15 discounts each set at its maturity, then diversifies across
    // counterparties. Preserve the checked result when every set is distinct.
    let reduced = if p.layout.ba_counterparties.len() == ba.scva_by_counterparty.len() {
        ba.k_reduced
    } else {
        ql_xva::saccr::ba_cva_reduced_v16(
            p.layout
                .ba_counterparties
                .iter()
                .map(|sets| sum_components(sets.iter().map(|&i| ba.scva_by_counterparty[i]))),
        )
    };
    out[6] = reduced * DS_CVA_V16;
    out[3] = out[10] * e.im_funding_annuity;
    out[9] = sum_components([out[4], out[7], out[8]]) * e.capital_ratio;
    out[11] = out[9] * e.discounted_hurdle_annuity;
    out[12] += n.route_cost * f64::from(d.novation_lots);
    out[13] = n.upgrade_cost * f64::from(d.upgrade_units);
    out[14] = sum_components([out[0], -out[1], out[2], out[3], out[12], out[13], out[11]]);
    if out.iter().any(|x| !x.all_lanes_finite()) {
        return Err(invalid("nonfinite financial leaf"));
    }
    if out[9].val() > e.capital_cap || out[10].val() > e.im_cap {
        return Ok(false);
    }
    Ok(true)
}

fn leaf<T: SensitivityImScalar, const Q: usize>(
    p: &PreparedSaCvaCollateralGridV16<Q>,
    n: &Numbers<T>,
    d: &SaCvaDecisionV16,
    w: &mut Workspace<T>,
    materialize: bool,
) -> ResultV16<Option<Leaf>> {
    if !legal_state(
        p.context(),
        &p.layout,
        d,
        &mut w.quantities,
        &mut w.remaining,
        &mut w.pledged,
    ) {
        return Ok(None);
    }
    w.outputs.fill(T::zero());
    w.hedges.fill(T::zero());
    w.rows.clear();
    let Some(nondiff) = legal_values(p, n, d, w, materialize)? else {
        return Ok(None);
    };
    book_values(p, n, d, w);
    let mut sa = sa_values(&p.sa, w)?;
    sa.nondiff |= nondiff;
    Ok(finish_values(p, n, d, w)?.then_some(sa))
}

pub(super) struct SaIntervalWorkspace {
    h: Vec<I>,
    wc: Vec<I>,
    net: Vec<I>,
    buckets: Vec<(I, I)>,
}
impl SaIntervalWorkspace {
    pub(super) fn new(p: &PreparedSaCvaV16) -> Self {
        let z = I::point(0.0);
        let n = p.spec().factors.len();
        Self {
            h: vec![z; n],
            wc: vec![z; n],
            net: vec![z; n],
            buckets: vec![(z, z); p.buckets().len()],
        }
    }
}

// Bridge the point-scaled real quadratic to C1's leaf-scaled binary64 reduction.
// Zero terms in wide_fixed_norm are exact; only the same nonzero terms count.
fn rounded_norm(q_real: I, hi: f64, s0_val: f64, terms: usize) -> I {
    let ne = (terms + 8) as f64 * f64::EPSILON;
    if ne >= 1.0 {
        return I::unknown();
    }
    let dq = ((hi / s0_val).next_up().powi(2) * (ne / (1.0 - ne)) * terms as f64).next_up();
    let capital = (q_real + I::raw(-dq, dq)).positive().sqrt() * I::point(s0_val);
    // sqrt and rescaling roundings, including subnormal wide-norm leaves.
    (capital * I::raw(1.0 - 4.0 * f64::EPSILON, 1.0 + 4.0 * f64::EPSILON)
        + I::raw(0.0, 2.0 * f64::from_bits(1)))
    .positive()
}

/// Point scaling avoids interval-scale dependency. The outward bridge certifies
/// C1's rounded program, including signed correlations and capped signed S_b.
pub(super) fn sa_interval(
    p: &PreparedSaCvaV16,
    cva: &[I],
    hedges: &[I],
    w: &mut SaIntervalWorkspace,
) -> I {
    let n = cva.len();
    let z = I::point(0.0);
    let SaIntervalWorkspace {
        h,
        wc,
        net,
        buckets,
    } = w;
    h.fill(z);
    for (i, hedge) in p.spec().hedges.iter().enumerate() {
        if hedge.recognition != SaCvaHedgeRecognitionV16::Ineligible {
            for k in 0..n {
                h[k] = h[k] + hedges[i * n + k];
            }
        }
    }
    for k in 0..n {
        h[k] = h[k] * I::point(p.risk_weights()[k]);
        wc[k] = cva[k] * I::point(p.risk_weights()[k]);
        net[k] = wc[k] - h[k];
    }
    for (bi, b) in p.buckets().iter().enumerate() {
        let mut scale_box = z;
        let mut sum = z;
        for &k in &b.factor_indices {
            scale_box = scale_box.max(net[k].abs()).max(h[k].abs());
            sum = sum + net[k];
        }
        let Some((_, hi)) = scale_box.ends() else {
            return I::unknown();
        };
        if hi == 0.0 {
            buckets[bi] = (z, z);
            continue;
        }
        if !(1e-95..=1e95).contains(&hi) {
            return I::unknown();
        }
        let s0_val = f64::from_bits(hi.to_bits() & 0x7ff0_0000_0000_0000);
        let s0 = I::point(s0_val);
        let m = b.factor_indices.len();
        let r = I::point(0.01);
        let mut q_real = z;
        for (i, &k) in b.factor_indices.iter().enumerate() {
            q_real = q_real + (h[k] / s0).sqr() * r;
            for (j, &l) in b.factor_indices.iter().enumerate() {
                q_real = q_real + (net[k] / s0) * (net[l] / s0) * I::point(b.rho[i * m + j]);
            }
        }
        if let [k] = b.factor_indices.as_slice()
            && b.rho[0] == 1.0
        {
            // x = fl(wc - h) + h in R differs from wc by at most u*hi + eta.
            // Complete the square in x and h, retaining h only once.
            let pad = (f64::EPSILON * hi + 2.0 * f64::from_bits(1)).next_up();
            let wc_pad = wc[*k] + I::raw(-pad, pad);
            let xs = wc_pad / s0;
            let hs = h[*k] / s0;
            let one_r = I::point(1.0) + r;
            let q_comp = one_r * (hs - xs / one_r).sqr() + (r / one_r) * xs.sqr();
            q_real = q_real.intersect(q_comp);
        }
        let capital = rounded_norm(q_real, hi, s0_val, m + m * m);
        let capped = sum.min(capital).max(capital.neg());
        buckets[bi] = (capital, capped);
    }
    let mut delta = [z; 6];
    let mut vega = [z; 6];
    for class in p.classes() {
        // C1's single-bucket class norm is exactly K, including its wide branch.
        if let [b] = class.bucket_indices.as_slice() {
            let capital = buckets[*b].0 * I::point(p.spec().m_cva);
            if class.risk_type == SaCvaRiskTypeV16::Delta {
                delta[class.risk_class as usize] = capital;
            } else {
                vega[class.risk_class as usize] = capital;
            }
            continue;
        }
        let mut scale_box = z;
        for &b in &class.bucket_indices {
            scale_box = scale_box.max(buckets[b].0.abs());
        }
        let Some((_, hi)) = scale_box.ends() else {
            return I::unknown();
        };
        if hi == 0.0 {
            continue;
        }
        if !(1e-95..=1e95).contains(&hi) {
            return I::unknown();
        }
        let s0_val = f64::from_bits(hi.to_bits() & 0x7ff0_0000_0000_0000);
        let s0 = I::point(s0_val);
        let m = class.bucket_indices.len();
        let mut q_real = z;
        for (i, &b) in class.bucket_indices.iter().enumerate() {
            q_real = q_real + (buckets[b].0 / s0).sqr();
            for (j, &d) in class.bucket_indices.iter().enumerate() {
                if i != j {
                    q_real = q_real
                        + (buckets[b].1 / s0)
                            * (buckets[d].1 / s0)
                            * I::point(class.gamma[i * m + j]);
                }
            }
        }
        let capital = rounded_norm(q_real, hi, s0_val, m * m) * I::point(p.spec().m_cva);
        if class.risk_type == SaCvaRiskTypeV16::Delta {
            delta[class.risk_class as usize] = capital;
        } else {
            vega[class.risk_class as usize] = capital;
        }
    }
    delta.into_iter().fold(z, |a, b| a + b) + vega.into_iter().fold(z, |a, b| a + b)
}
fn hull_values(values: impl Iterator<Item = f64>) -> I {
    let mut result = None;
    for v in values {
        result = Some(result.map_or(I::point(v), |a: I| a.hull(I::point(v))));
    }
    result.unwrap_or(I::point(0.0))
}
fn prefix_boxes(radices: [usize; 6], prefix: usize) -> Vec<[[usize; 2]; 6]> {
    let mut boxes = Vec::new();
    let mut fixed = [[0; 2]; 6];
    let mut remaining = prefix;
    for i in 0..6 {
        let stride: usize = radices[i + 1..].iter().product();
        let count = remaining / stride;
        if count > 0 {
            let mut b = fixed;
            b[i] = [0, count - 1];
            for j in i + 1..6 {
                b[j] = [0, radices[j] - 1];
            }
            boxes.push(b);
        }
        remaining %= stride;
        if remaining == 0 {
            break;
        }
        fixed[i] = [count, count];
    }
    boxes
}
fn box_count(ranges: [[usize; 2]; 6]) -> usize {
    ranges.iter().map(|r| r[1] - r[0] + 1).product()
}
fn box_ranks(radices: [usize; 6], ranges: [[usize; 2]; 6]) -> impl Iterator<Item = usize> {
    (0..box_count(ranges)).map(move |mut offset| {
        let mut digits = [0; 6];
        for i in (0..6).rev() {
            let width = ranges[i][1] - ranges[i][0] + 1;
            digits[i] = ranges[i][0] + offset % width;
            offset /= width;
        }
        digits
            .iter()
            .zip(radices)
            .fold(0, |rank, (d, r)| rank * r + d)
    })
}
struct NodeBound {
    objective: I,
    infeasible: bool,
}
impl NodeBound {
    fn lower(&self) -> Option<f64> {
        self.objective.ends().map(|(lo, _)| lo)
    }
    fn prunes(&self, incumbent: Option<f64>, lower: &mut Option<f64>) -> bool {
        if self.infeasible {
            return true;
        }
        if let Some(lo) = self.lower()
            && incumbent.is_some_and(|v| lo > v)
        {
            *lower = Some(lower.map_or(lo, |x| x.min(lo)));
            return true;
        }
        false
    }
}
struct BoundWorkspace {
    quantities: Vec<Vec<I>>,
    remaining: Vec<I>,
    collateral: Vec<I>,
    cva: Vec<I>,
    hedges: Vec<I>,
    sa: SaIntervalWorkspace,
}
impl BoundWorkspace {
    fn new<const Q: usize>(p: &PreparedSaCvaCollateralGridV16<Q>) -> Self {
        let c = p.context();
        let z = I::point(0.0);
        Self {
            quantities: vec![vec![z; c.units.len()]; c.legal_sets.len()],
            remaining: vec![z; c.assets.len()],
            collateral: vec![z; c.legal_sets.len()],
            cva: vec![z; c.sa_cva.factors.len()],
            hedges: vec![z; c.hedges.len() * c.sa_cva.factors.len()],
            sa: SaIntervalWorkspace::new(&p.sa),
        }
    }
}
fn bound<const Q: usize>(
    p: &PreparedSaCvaCollateralGridV16<Q>,
    ranges: [[usize; 2]; 6],
    w: &mut BoundWorkspace,
) -> NodeBound {
    let c = p.context();
    let l = &p.layout;
    let n = &p.scalar;
    let z = I::point(0.0);
    let d = &c.domain;
    let choices = [&d.single_name_lots, &d.index_lots, &d.market_lots];
    let h: [I; 3] = std::array::from_fn(|i| {
        hull_values(
            (ranges[i][0]..=ranges[i][1]).map(|j| choices[i].get(j).copied().unwrap_or(0) as f64),
        )
    });
    let upgrade = hull_values(
        (ranges[4][0]..=ranges[4][1])
            .map(|j| f64::from(d.upgrade_units.get(j).copied().unwrap_or(0))),
    );
    let route = hull_values(
        (ranges[5][0]..=ranges[5][1])
            .map(|j| f64::from(d.novation_lots.get(j).copied().unwrap_or(0))),
    );
    let BoundWorkspace {
        quantities,
        remaining,
        collateral,
        cva,
        hedges,
        sa,
    } = w;
    for q in &mut *quantities {
        q.fill(z);
    }
    for (i, u) in c.units.iter().enumerate() {
        quantities[l.unit_sets[i]][i] = I::point(f64::from(u.lots));
    }
    for (i, &u) in l.hedge_units.iter().enumerate() {
        quantities[l.unit_sets[u]][u] = h[i];
    }
    for (left, a) in remaining.iter_mut().zip(&c.assets) {
        *left = I::point(a.inventory) - I::point(a.encumbered);
    }
    let mut infeasible = false;
    if let Some(Financing {
        input: a,
        output: b,
        provider: u,
        limit,
        ..
    }) = l.transform
    {
        let t = c.transformation.as_ref().unwrap();
        infeasible |= upgrade.ends().is_some_and(|(lo, _)| lo > f64::from(limit));
        remaining[a] = remaining[a] - upgrade * I::point(t.input_per_unit);
        remaining[b] = remaining[b] + upgrade * I::point(t.output_per_unit);
        quantities[l.unit_sets[u]][u] = upgrade;
    }
    if let Some((u, s)) = l.route {
        let r = c.novation.as_ref().unwrap();
        let cap = if r.consent {
            r.max_lots.min(c.units[u].lots)
        } else {
            0
        };
        infeasible |= route.ends().is_some_and(|(lo, _)| lo > f64::from(cap));
        quantities[l.unit_sets[u]][u] = quantities[l.unit_sets[u]][u] - route;
        quantities[s][u] = quantities[s][u] + route;
    }
    // Hull actual resolved bundle coefficients; no midpoint eligibility/maturity choice.
    for (a, left) in remaining.iter_mut().enumerate() {
        let mut enclosure = None;
        for bundle in &l.bundles[ranges[3][0]..=ranges[3][1]] {
            let mut value = *left;
            for &(asset, _, units) in bundle {
                if asset == a {
                    value = value - I::point(units);
                }
            }
            enclosure = Some(enclosure.map_or(value, |x: I| x.hull(value)));
        }
        *left = enclosure.unwrap_or(*left);
    }
    for (s, col) in collateral.iter_mut().enumerate() {
        let mut per_bundle = None;
        for j in ranges[3][0]..=ranges[3][1] {
            let mut v = z;
            for &(a, si, units) in &l.bundles[j] {
                if si == s {
                    let lots = quantities[s]
                        .iter()
                        .map(|q| q.ends().unwrap_or((f64::NEG_INFINITY, f64::INFINITY)));
                    let (lo, hi) = l.posting_range(c, a, s, lots);
                    v = v + I::point(n.prices[a]) * I::point(units) * I::raw(lo, hi);
                }
            }
            per_bundle = Some(per_bundle.map_or(v, |a: I| a.hull(v)));
        }
        *col = per_bundle.unwrap_or(z);
        infeasible |= col
            .ends()
            .is_some_and(|(lo, _)| lo > c.legal_sets[s].collateral_cap);
    }
    infeasible |= remaining
        .iter()
        .any(|x| x.ends().is_some_and(|(_, hi)| hi < 0.0));
    if infeasible {
        return NodeBound {
            objective: I::unknown(),
            infeasible: true,
        };
    }
    cva.fill(z);
    let mut acva = z;
    let mut adva = z;
    let mut market = I::point(n.unallocated_market);
    let mut rc = z;
    let mut ccr = z;
    for (s, set) in c.legal_sets.iter().enumerate() {
        let mut mtm = z;
        for (u, unit) in n.units.iter().enumerate() {
            let lots = quantities[s][u];
            if !l.transform.is_some_and(|x| x.provider == u) {
                mtm = mtm + I::point(unit.mtm) * lots;
            }
        }

        let nica = I::point(set.nica);
        let mut r = mtm - (nica - collateral[s]);
        if set.margined {
            // CRE52.2 selects by total EAD. Either RC can therefore enter FVA.
            r = r
                .max(I::point(set.threshold) + I::point(set.mta) - nica)
                .min(mtm - nica);
        }
        let r = r.positive();
        let mut sft = z;
        if let Some(loan) = l.transform
            && l.unit_sets[loan.provider] == s
        {
            let a = loan.input;
            let t = c.transformation.as_ref().unwrap();
            // This is identically zero at zero lots, matching the inactive branch.
            sft = (I::point(n.prices[a])
                * (I::point(t.input_per_unit) * upgrade)
                * I::point(l.collateral_factors[a][s].base)
                - I::point(loan.recognized_cash) * upgrade)
                .positive();
        }
        // PFE is nonnegative; this remains a partial lower bound, not an upper bound.
        rc = rc + r;
        ccr = ccr + (r * I::point(1.4) + sft) * I::point(set.ccr_risk_weight);
    }
    for (u, unit) in c.units.iter().enumerate() {
        let hedge = l.hedge_units.iter().position(|i| *i == u);
        let lots = if let Some(i) = hedge {
            h[i]
        } else if l.transform.is_some_and(|x| x.provider == u) {
            upgrade
        } else {
            I::point(f64::from(unit.lots))
        };
        let gross = lots.abs();
        acva = acva + I::point(n.units[u].cva) * gross;
        adva = adva + I::point(n.units[u].dva) * gross;
        if !hedge.is_some_and(|h| {
            c.sa_cva.hedges[h].recognition == SaCvaHedgeRecognitionV16::EligibleExternalWhole
        }) {
            market = market + I::point(n.units[u].market) * gross;
        }
        for (k, &value) in n.units[u].sensitivities.iter().enumerate() {
            cva[k] = cva[k] + I::point(value) * lots;
        }
    }
    for (i, values) in n.hedge_sens.iter().enumerate() {
        for (k, &value) in values.iter().enumerate() {
            hedges[i * cva.len() + k] = I::point(value) * h[i];
        }
    }
    let sa = sa_interval(&p.sa, cva, hedges, sa);
    let capital = (ccr + sa * I::point(12.5) + market) * I::point(c.economics.capital_ratio);
    infeasible |= capital
        .ends()
        .is_some_and(|(lo, _)| lo > c.economics.capital_cap);
    let mut cost = z;
    for (i, x) in n.hedge_cost.iter().enumerate() {
        cost = cost + I::point(*x) * h[i].abs();
    }
    cost = cost + I::point(n.route_cost) * route;
    let lower = (((acva - adva + rc * I::point(c.economics.funding_annuity)) + z) + cost)
        + I::point(n.upgrade_cost) * upgrade
        + capital * I::point(c.economics.discounted_hurdle_annuity);
    // Omitted MVA/PFE terms are nonnegative. Every successful leaf is finite.
    let objective = lower
        .ends()
        .map_or(I::unknown(), |(lo, _)| I::raw(lo, f64::MAX));
    NodeBound {
        objective,
        infeasible,
    }
}
/// Diagnostic enclosure over all descendants, including interior discrete choices.
pub fn enclose_sa_cva_collateral_box_v16<const Q: usize>(
    p: &PreparedSaCvaCollateralGridV16<Q>,
    ranges: [[usize; 2]; 6],
) -> ResultV16<SaCvaBoundV16> {
    if ranges
        .iter()
        .zip(p.layout.radices)
        .any(|(r, n)| r[0] > r[1] || r[1] >= n)
    {
        return Err(invalid("invalid decision box"));
    }
    Ok(SaCvaBoundV16 {
        interval: bound(p, ranges, &mut BoundWorkspace::new(p)).objective,
    })
}
pub(super) fn tie_cmp(
    a: &SaCvaDecisionV16,
    av: f64,
    b: &SaCvaDecisionV16,
    bv: f64,
) -> std::cmp::Ordering {
    av.total_cmp(&bv)
        .then_with(|| {
            a.transformed_gross_units
                .total_cmp(&b.transformed_gross_units)
        })
        .then_with(|| a.novated_gross_face.total_cmp(&b.novated_gross_face))
        .then_with(|| a.hedge_gross_turnover.total_cmp(&b.hedge_gross_turnover))
        .then_with(|| a.rank.cmp(&b.rank))
}
fn replay<const Q: usize>(
    p: &PreparedSaCvaCollateralGridV16<Q>,
    d: SaCvaDecisionV16,
    tied: bool,
) -> ResultV16<Box<SaCvaCollateralWinnerV16<Q>>> {
    let mut work = Workspace::new(p);
    let v = leaf(p, &p.jets, &d, &mut work, true)?
        .ok_or_else(|| invalid("winner replay infeasible"))?;
    Ok(materialize_winner(p, d, tied, work, v))
}

// Materialize the public inline array only after the nested financial calls return.
fn materialize_winner<const Q: usize>(
    p: &PreparedSaCvaCollateralGridV16<Q>,
    d: SaCvaDecisionV16,
    tied: bool,
    work: Workspace<Dual2<Q>>,
    v: Leaf,
) -> Box<SaCvaCollateralWinnerV16<Q>> {
    let standalone: Vec<f64> = work
        .quantities
        .iter()
        .map(|q| {
            q.iter()
                .zip(&p.scalar.units)
                .map(|(lots, u)| lots.abs() * u.cva)
                .sum()
        })
        .collect();
    let cva_rwa = attribute_capital(work.outputs[7].val, &standalone, &standalone);
    let market_rwa = attribute_capital(work.outputs[8].val, &standalone, &standalone);
    let bases: Vec<_> = work
        .rows
        .iter()
        .enumerate()
        .map(|(i, r)| r.ccr_rwa + cva_rwa[i] + market_rwa[i])
        .collect();
    let capitals = attribute_capital(work.outputs[9].val, &bases, &bases);
    let kva = attribute_capital(work.outputs[11].val, &capitals, &capitals);
    let attribution = work
        .rows
        .iter()
        .enumerate()
        .map(|(i, r)| SaCvaAttributionV16 {
            legal_set: Some(r.id.clone()),
            required_capital: capitals[i],
            kva: kva[i],
        })
        .collect();
    let unallocated_market = SaCvaAttributionV16 {
        legal_set: None,
        required_capital: if work.rows.is_empty() {
            work.outputs[9].val
        } else {
            0.0
        },
        kva: if work.rows.is_empty() {
            work.outputs[11].val
        } else {
            0.0
        },
    };
    Box::new(SaCvaCollateralWinnerV16 {
        decision: d,
        outputs: *work.outputs,
        legal_sets: work.rows,
        remaining_inventory: work.remaining,
        pledged_inventory: work.pledged,
        sa_buckets: work
            .sa
            .bucket_numbers()
            .iter()
            .map(|b| SaCvaBucketNumbersV16 {
                net_sum: b.net_sum.val,
                hedge_square_sum: b.hedge_square_sum.val,
                capital: b.capital.val,
                capped_sum: b.capped_sum.val,
                non_differentiable: b.non_differentiable,
            })
            .collect(),
        sa_delta_by_class: v.delta_by_class,
        sa_vega_by_class: v.vega_by_class,
        attribution,
        unallocated_market,
        non_differentiable: v.nondiff,
        decision_tie: tied,
    })
}
fn solve<const Q: usize>(
    p: &PreparedSaCvaCollateralGridV16<Q>,
    budget: usize,
    bnb: bool,
) -> ResultV16<SaCvaCollateralReportV16<Q>> {
    let prefix = budget.min(p.cardinality());
    let mut work = Workspace::new(p);
    let mut best: Option<(SaCvaDecisionV16, f64)> = None;
    let mut tied = false;
    let mut priced = 0;
    let mut pruned = 0;
    let mut uncertified = 0;
    let mut lower: Option<f64> = None;
    let mut bounds = BoundWorkspace::new(p);
    let priority = |b: &Option<NodeBound>| {
        b.as_ref()
            .and_then(NodeBound::lower)
            .unwrap_or(f64::NEG_INFINITY)
    };
    let mut stack: Vec<_> = prefix_boxes(p.layout.radices, prefix)
        .into_iter()
        .map(|ranges| {
            let b = (bnb && box_count(ranges) > 1).then(|| bound(p, ranges, &mut bounds));
            (ranges, b)
        })
        .collect();
    stack.sort_by(|a, b| priority(&b.1).total_cmp(&priority(&a.1)));
    while let Some((ranges, b)) = stack.pop() {
        let count = box_count(ranges);
        if let Some(b) = b {
            if b.prunes(best.as_ref().map(|(_, v)| *v), &mut lower) {
                pruned += count;
                continue;
            }
            if b.lower().is_none() {
                uncertified += 1;
            }
        }
        if bnb && count > 2 {
            // Resolve coupled hedge choices first; ties still use the full decision key.
            let axis = [0, 1, 2, 4, 3, 5]
                .into_iter()
                .find(|&i| ranges[i][0] < ranges[i][1])
                .unwrap();
            let mid = ranges[axis][0] + (ranges[axis][1] - ranges[axis][0]) / 2;
            let mut left = ranges;
            left[axis][1] = mid;
            let mut right = ranges;
            right[axis][0] = mid + 1;
            let mut children = [left, right].map(|ranges| {
                let b = (box_count(ranges) > 1).then(|| bound(p, ranges, &mut bounds));
                (ranges, b)
            });
            // LIFO: push higher lower bounds first to visit the most promising child.
            children.sort_by(|a, b| priority(&b.1).total_cmp(&priority(&a.1)));
            for (ranges, b) in children {
                if b.as_ref()
                    .is_some_and(|b| b.prunes(best.as_ref().map(|(_, v)| *v), &mut lower))
                {
                    pruned += box_count(ranges);
                } else {
                    stack.push((ranges, b));
                }
            }
            continue;
        }
        for rank in box_ranks(p.layout.radices, ranges) {
            priced += 1;
            let d = decode(p.context(), &p.layout, rank);
            if leaf(p, &p.scalar, &d, &mut work, false)?.is_some() {
                let value = work.outputs[14];
                lower = Some(lower.map_or(value, |x| x.min(value)));
                match &best {
                    None => best = Some((d, value)),
                    Some((old, v)) => {
                        let same = value.total_cmp(v).is_eq();
                        if tie_cmp(&d, value, old, *v).is_lt() {
                            if !same {
                                tied = false;
                            }
                            tied |= same;
                            best = Some((d, value));
                        } else if same {
                            tied = true;
                        }
                    }
                }
            }
        }
    }
    let winner = match best {
        Some((d, scalar)) => {
            let w = replay(p, d, tied)?;
            if !same_bits(w.outputs[14].val, scalar) {
                return Err(invalid("scalar/AD primal mismatch"));
            }
            Some(w)
        }
        None => None,
    };
    finish_report(p, prefix, priced, pruned, uncertified, lower, winner)
}

fn finish_report<const Q: usize>(
    p: &PreparedSaCvaCollateralGridV16<Q>,
    prefix: usize,
    priced: usize,
    pruned: usize,
    uncertified: usize,
    lower: Option<f64>,
    winner: Option<Box<SaCvaCollateralWinnerV16<Q>>>,
) -> ResultV16<SaCvaCollateralReportV16<Q>> {
    let status = if prefix < p.cardinality() {
        SaCvaCollateralSearchStatusV16::BudgetLimited
    } else if winner.is_none() {
        SaCvaCollateralSearchStatusV16::InfeasibleGrid
    } else {
        SaCvaCollateralSearchStatusV16::GlobalGridOptimum
    };
    let incumbent_enclosure = winner.as_ref().map(|w| SaCvaBoundV16 {
        interval: I::point(w.outputs[14].val),
    });
    let report = SaCvaCollateralReportV16 {
        context: p.context().clone(),
        model_scope: SA_CVA_MODEL_SCOPE_V16.into(),
        proof_scope: SA_CVA_PROOF_SCOPE_V16,
        full_cardinality: p.cardinality(),
        searched_prefix: prefix,
        priced_leaves: priced,
        pruned_leaves: pruned,
        uncertified_nodes: uncertified,
        status,
        winner: winner.map(|w| *w),
        search_domain_lower_bound: lower,
        incumbent_enclosure,
    };
    report.validate_layout(&p.layout)?;
    Ok(report)
}
pub fn solve_sa_cva_collateral_exhaustive_v16<const Q: usize>(
    prepared: &PreparedSaCvaCollateralGridV16<Q>,
    budget: usize,
) -> ResultV16<SaCvaCollateralReportV16<Q>> {
    solve(prepared, budget, false)
}
pub fn solve_sa_cva_collateral_bnb_v16<const Q: usize>(
    prepared: &PreparedSaCvaCollateralGridV16<Q>,
    budget: usize,
) -> ResultV16<SaCvaCollateralReportV16<Q>> {
    solve(prepared, budget, true)
}
fn near(a: f64, b: f64) -> bool {
    a.is_finite() && b.is_finite() && (a - b).abs() <= 2e-10 * (1.0 + a.abs().max(b.abs()))
}
impl<const Q: usize> SaCvaCollateralReportV16<Q> {
    /// Check search accounting and reprice the selected decision against the
    /// recorded inputs. This does not repeat the search for ties or a better leaf.
    pub fn validate(&self) -> ResultV16<()> {
        let p = prepare_grid::<Q>(&self.context)?;
        self.validate_layout(&p.layout)?;
        if let Some(w) = &self.winner {
            let decision = decode(&self.context, &p.layout, w.decision.rank);
            let expected = replay(&p, decision, w.decision_tie)?;
            // Dual2 equality compares only primals.
            if expected.as_ref() != w
                || !expected
                    .outputs
                    .iter()
                    .zip(&w.outputs)
                    .all(|(a, b)| same_jet(a, b))
            {
                return Err(invalid("winner differs from selected decision"));
            }
        }
        Ok(())
    }

    fn validate_layout(&self, layout: &Layout) -> ResultV16<()> {
        if self.full_cardinality != layout.total
            || self.priced_leaves.checked_add(self.pruned_leaves) != Some(self.searched_prefix)
            || self.searched_prefix > self.full_cardinality
            // Only internal nodes are bounded. No singleton can be pruned.
            || self.uncertified_nodes > self.searched_prefix.saturating_sub(1)
            || self.pruned_leaves == 1
            || self.context.quotes.len() != Q
            || self.model_scope != SA_CVA_MODEL_SCOPE_V16
            || self.proof_scope != SA_CVA_PROOF_SCOPE_V16
        {
            return Err(invalid("search coverage/registry"));
        }
        let expected = if self.searched_prefix < self.full_cardinality {
            SaCvaCollateralSearchStatusV16::BudgetLimited
        } else if self.winner.is_some() {
            SaCvaCollateralSearchStatusV16::GlobalGridOptimum
        } else {
            SaCvaCollateralSearchStatusV16::InfeasibleGrid
        };
        if self.status != expected {
            return Err(invalid("search status"));
        }
        if let Some(w) = &self.winner {
            let v: [f64; 15] = std::array::from_fn(|i| w.outputs[i].val);
            let e = &self.context.economics;
            let identities_hold = |v: [f64; 15], derivative: bool| {
                let sum = |terms: &[f64]| {
                    if derivative {
                        ql_xva::simm::exact_dot(terms.iter().map(|&x| (x, 1.)))
                    } else {
                        terms.iter().fold(0., |s, &x| s + x)
                    }
                };
                near(v[7], 12.5 * v[5])
                    && near(v[9], e.capital_ratio * sum(&[v[4], v[7], v[8]]))
                    && near(v[11], e.discounted_hurdle_annuity * v[9])
                    && near(v[3], e.im_funding_annuity * v[10])
                    && near(v[14], sum(&[v[0], -v[1], v[2], v[3], v[12], v[13], v[11]]))
            };
            if w.decision.rank >= self.searched_prefix
                || self.priced_leaves == 0
                || (w.decision_tie && self.priced_leaves < 2)
                || w.outputs.iter().any(|j| {
                    !j.all_lanes_finite()
                        || (0..Q).any(|a| (0..Q).any(|b| !near(j.d2[a][b], j.d2[b][a])))
                })
                || self.incumbent_enclosure.is_none_or(|b| !b.contains(v[14]))
                || self
                    .search_domain_lower_bound
                    .is_none_or(|b| !b.is_finite() || b > v[14])
                || !identities_hold(v, false)
                || v[9] > e.capital_cap
                || v[10] > e.im_cap
            {
                return Err(invalid("output lanes/objective/proof/caps"));
            }
            if w.legal_sets.len() != self.context.legal_sets.len()
                || w.attribution.len() != w.legal_sets.len()
                || w.remaining_inventory.len() != self.context.assets.len()
                || w.pledged_inventory.len() != self.context.assets.len()
            {
                return Err(invalid("missing attribution/inventory"));
            }
            if financial_values(w).iter().any(|x| !x.is_finite())
                || w.unallocated_market.legal_set.is_some()
                || w.sa_buckets.iter().any(|b| {
                    b.hedge_square_sum < 0.0 || b.capital < 0.0 || b.capped_sum.abs() > b.capital
                })
                || !near(
                    v[5],
                    w.sa_delta_by_class.iter().sum::<f64>()
                        + w.sa_vega_by_class.iter().sum::<f64>(),
                )
                || !near(
                    v[2],
                    w.legal_sets.iter().map(|r| r.rc).sum::<f64>() * e.funding_annuity,
                )
            {
                return Err(invalid("financial rows/class totals"));
            }
            let j = &w.outputs;
            if (0..Q).any(|i| {
                !identities_hold(std::array::from_fn(|k| j[k].d1[i]), true)
                    || (0..Q)
                        .any(|l| !identities_hold(std::array::from_fn(|k| j[k].d2[i][l]), true))
            }) {
                return Err(invalid("output jet decomposition"));
            }
            unique(w.legal_sets.iter().map(|r| r.id.as_str()))?;
            for (i, r) in w.legal_sets.iter().enumerate() {
                if r.id != self.context.legal_sets[i].id
                    || w.attribution[i].legal_set.as_deref() != Some(r.id.as_str())
                    || [
                        r.rc,
                        r.addon,
                        r.pfe,
                        r.ead,
                        r.ccr_rwa,
                        r.sft_exposure,
                        r.collateral,
                    ]
                    .iter()
                    .any(|x| !finite_nonnegative(*x))
                    || !(0.05..=1.0).contains(&r.multiplier)
                    || !near(r.pfe, r.multiplier * r.addon)
                    || !near(r.ead, 1.4 * (r.rc + r.pfe))
                    || !near(
                        r.ccr_rwa,
                        (r.ead + r.sft_exposure) * self.context.legal_sets[i].ccr_risk_weight,
                    )
                {
                    return Err(invalid("legal set identities"));
                }
            }
            if !near(v[4], w.legal_sets.iter().map(|r| r.ccr_rwa).sum())
                || !near(
                    v[9],
                    w.attribution
                        .iter()
                        .map(|r| r.required_capital)
                        .sum::<f64>()
                        + w.unallocated_market.required_capital,
                )
                || !near(
                    v[11],
                    w.attribution.iter().map(|r| r.kva).sum::<f64>() + w.unallocated_market.kva,
                )
                || w.attribution
                    .iter()
                    .chain([&w.unallocated_market])
                    .any(|a| !finite_nonnegative(a.required_capital) || !finite_nonnegative(a.kva))
                || w.remaining_inventory
                    .iter()
                    .chain(&w.pledged_inventory)
                    .any(|x| !finite_nonnegative(*x))
            {
                return Err(invalid("attribution conservation"));
            }
        } else if self.incumbent_enclosure.is_some() || self.search_domain_lower_bound.is_some() {
            return Err(invalid("proof without incumbent"));
        }
        Ok(())
    }
}
fn financial_values<const Q: usize>(w: &SaCvaCollateralWinnerV16<Q>) -> Vec<f64> {
    let mut v = vec![
        w.decision.transformed_gross_units,
        w.decision.novated_gross_face,
        w.decision.hedge_gross_turnover,
    ];
    for j in &w.outputs {
        v.push(j.val);
        v.extend(&j.d1);
        v.extend(j.d2.iter().flatten());
    }
    for r in &w.legal_sets {
        v.extend([
            r.rc,
            r.addon,
            r.multiplier,
            r.pfe,
            r.ead,
            r.ccr_rwa,
            r.sft_exposure,
            r.collateral,
        ]);
        v.extend(&r.lots);
    }
    v.extend(&w.remaining_inventory);
    v.extend(&w.pledged_inventory);
    v.extend(&w.sa_delta_by_class);
    v.extend(&w.sa_vega_by_class);
    for b in &w.sa_buckets {
        v.extend([b.net_sum, b.hedge_square_sum, b.capital, b.capped_sum]);
    }
    for a in w.attribution.iter().chain([&w.unallocated_market]) {
        v.extend([a.required_capital, a.kva]);
    }
    v
}
pub fn compare_sa_cva_collateral_reports_v16<const Q: usize>(
    baseline: &SaCvaCollateralReportV16<Q>,
    optimized: &SaCvaCollateralReportV16<Q>,
) -> ResultV16<SaCvaCollateralParityV16> {
    baseline.validate()?;
    optimized.validate()?;
    let mut bits = baseline.context == optimized.context
        && baseline
            .context
            .quotes
            .iter()
            .zip(&optimized.context.quotes)
            .all(|(a, b)| same_bits(a.raw_value, b.raw_value) && same_bits(a.unit, b.unit))
        && baseline.model_scope == optimized.model_scope
        && baseline.proof_scope == optimized.proof_scope
        && baseline.full_cardinality == optimized.full_cardinality
        && baseline.searched_prefix == optimized.searched_prefix
        && baseline.status == optimized.status;
    let mut diff: f64 = 0.0;
    match (&baseline.winner, &optimized.winner) {
        (Some(a), Some(b)) => {
            bits &= a == b;
            let av = financial_values(a);
            let bv = financial_values(b);
            bits &= av.len() == bv.len();
            for (x, y) in av.into_iter().zip(bv) {
                bits &= same_bits(x, y);
                diff = diff.max((x - y).abs());
            }
        }
        (None, None) => {}
        _ => {
            bits = false;
            diff = f64::INFINITY;
        }
    }
    Ok(SaCvaCollateralParityV16 {
        parity_diff: diff,
        financial_bits_equal: bits,
    })
}

/// Evaluate one canonical proposal without searching. Used for independent
/// enclosure checks and branch-local quote-risk inspection.
pub fn evaluate_sa_cva_collateral_decision_v16<const Q: usize>(
    p: &PreparedSaCvaCollateralGridV16<Q>,
    rank: usize,
) -> ResultV16<Option<SaCvaCollateralWinnerV16<Q>>> {
    if rank >= p.cardinality() {
        return Err(invalid("decision rank"));
    }
    let d = decode(p.context(), &p.layout, rank);
    let mut w = Workspace::new(p);
    if leaf(p, &p.scalar, &d, &mut w, false)?.is_none() {
        return Ok(None);
    }
    replay(p, d, false).map(|w| Some(*w))
}

pub use self::{
    PreparedSaCvaCollateralGridV16 as PreparedSaCvaCollateralGrid,
    SaCvaCollateralBnbSpecV16 as SaCvaCollateralBnbSpec,
    SaCvaCollateralContextV16 as SaCvaCollateralContext,
    SaCvaCollateralParityV16 as SaCvaCollateralParity,
    SaCvaCollateralReportV16 as SaCvaCollateralReport,
    SaCvaCollateralWinnerV16 as SaCvaCollateralWinner,
    compare_sa_cva_collateral_reports_v16 as compare_sa_cva_collateral_reports,
    evaluate_sa_cva_collateral_decision_v16 as evaluate_sa_cva_collateral_decision,
    prepare_sa_cva_collateral_grid_v16 as prepare_sa_cva_collateral_grid,
    solve_sa_cva_collateral_bnb_v16 as solve_sa_cva_collateral_bnb,
    solve_sa_cva_collateral_exhaustive_v16 as solve_sa_cva_collateral_exhaustive,
};
