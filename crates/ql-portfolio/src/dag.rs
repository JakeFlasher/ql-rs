use ql_ad::{Dual, Real, TapeVar};
use ql_curves::{
    CalibratedCurveSystem, DiscountCurve, DiscountCurveId, DiscountCurveSlice, ForwardIndexId,
    MarketContext, YieldTermStructure,
};
use ql_instruments::{SwapType, VanillaSwapSpec};
use ql_models::{HestonParams, heston_cos_price, try_price_optimal_contour_strip};
use ql_rates::{BermudanSwaption, HullWhiteBermudanTreeEngine, SwaptionSettlement};
use ql_scripting::BytecodeProgram;
use ql_time::{BitsetCalendar, BusinessDayConvention, Date, DayCounter, Frequency, Period};
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

const TENORS: [f64; 3] = [1.0, 2.0, 5.0];

/// Structured failures returned by the strict portfolio evaluation API.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PortfolioError {
    #[error("portfolio trade ids must be unique (duplicate id {0})")]
    DuplicateTradeId(usize),
    #[error("{0}")]
    CurveCalibration(String),
    #[error("curve cache unavailable after calibration")]
    CacheUnavailable,
    #[error("invalid convertible input: {0}")]
    InvalidConvertibleInput(String),
    #[error("portfolio numerical overflow: {0}")]
    Numerical(String),
}

/// Return a stable bit-level representation of an IEEE-754 value for exact
/// dependency comparisons.
///
/// Rust's `f64::to_bits` preserves the sign bit of zero and all NaN payloads,
/// which is useful for bit-level work but not for raw equality: `-0.0` and
/// `0.0` have the same numerical meaning and two NaNs should not create two
/// independent market states.  Keep this helper as the single canonicalisation
/// point used by portfolio dependency comparisons.
#[inline]
pub fn canonical_f64_bits(x: f64) -> u64 {
    if x == 0.0 {
        0.0_f64.to_bits()
    } else if x.is_nan() {
        0x7ff8_0000_0000_0000_u64
    } else {
        x.to_bits()
    }
}

fn same_f64(a: f64, b: f64) -> bool {
    canonical_f64_bits(a) == canonical_f64_bits(b)
}

fn same_heston(a: &HestonParams<f64>, b: &HestonParams<f64>) -> bool {
    same_f64(a.v0, b.v0)
        && same_f64(a.kappa, b.kappa)
        && same_f64(a.theta, b.theta)
        && same_f64(a.sigma_v, b.sigma_v)
        && same_f64(a.rho, b.rho)
}

fn same_curve_snapshot(a: &MarketSnapshot, b: &MarketSnapshot) -> bool {
    a.curve_fingerprint() == b.curve_fingerprint()
}

fn same_curve_prefix(a: &MarketSnapshot, b: &MarketSnapshot, maturity_tenor_idx: usize) -> bool {
    let end = maturity_tenor_idx.min(TENORS.len() - 1);
    a.ref_date == b.ref_date
        && a.ois_quotes[..=end]
            .iter()
            .zip(&b.ois_quotes[..=end])
            .all(|(x, y)| same_f64(*x, *y))
}

/// Compare market snapshots directly, without allocations.
///
/// Market snapshots are used as dependency keys in several long-lived
/// services.  Keeping the comparison bit-canonical makes `-0.0`/`NaN`
/// handling deterministic while the slice walk remains allocation-free.
pub fn same_market_snapshot(a: &MarketSnapshot, b: &MarketSnapshot) -> bool {
    same_curve_snapshot(a, b)
        && a.inflation_quotes.len() == b.inflation_quotes.len()
        && a.inflation_quotes
            .iter()
            .zip(&b.inflation_quotes)
            .all(|((ak, av), (bk, bv))| ak == bk && same_f64(*av, *bv))
        && same_heston(&a.heston_params, &b.heston_params)
        && same_f64(a.eq_spot, b.eq_spot)
        && same_f64(a.eq_vol, b.eq_vol)
}

fn same_market_for_trade(a: &MarketSnapshot, b: &MarketSnapshot, trade: &PortfolioTrade) -> bool {
    match trade {
        PortfolioTrade::IrsSwap { .. } | PortfolioTrade::BermudanSwaption { .. } => {
            same_curve_snapshot(a, b)
        }
        PortfolioTrade::ScriptedNote { .. } => {
            same_curve_snapshot(a, b)
                && same_f64(a.eq_spot, b.eq_spot)
                && same_f64(a.eq_vol, b.eq_vol)
        }
        PortfolioTrade::ConvertibleBond {
            maturity_tenor_idx, ..
        } => {
            same_curve_prefix(a, b, *maturity_tenor_idx)
                && same_f64(a.eq_spot, b.eq_spot)
                && same_f64(a.eq_vol, b.eq_vol)
        }
        PortfolioTrade::HestonEuropeanOption { .. } => {
            same_curve_snapshot(a, b)
                && same_f64(a.eq_spot, b.eq_spot)
                && same_heston(&a.heston_params, &b.heston_params)
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MarketSnapshot {
    pub ref_date: Date,
    pub ois_quotes: [f64; 3],
    pub fwd_quotes: [f64; 3],
    pub inflation_quotes: Vec<(String, f64)>,
    pub heston_params: HestonParams<f64>,
    pub eq_spot: f64,
    pub eq_vol: f64,
}
impl MarketSnapshot {
    fn curve_fingerprint(&self) -> CurveCacheFingerprint {
        CurveCacheFingerprint {
            ref_date: self.ref_date.0,
            ois_quotes: self.ois_quotes.map(canonical_f64_bits),
            fwd_quotes: self.fwd_quotes.map(canonical_f64_bits),
        }
    }

    fn market_context(&self, ois: DiscountCurve, forward: DiscountCurve) -> MarketContext<f64> {
        MarketContext::new()
            .with_reference_date(self.ref_date)
            .with_discount_curve(DiscountCurveId::USD_SOFR, ois)
            .with_forward_curve(ForwardIndexId::USD_SOFR, forward)
            .with_spot("EQ", self.eq_spot)
            .with_vol("EQ", self.eq_vol)
    }

    /// Display adapter with exponential curves if the quoted swaps cannot be calibrated.
    pub fn to_market_context(&self) -> MarketContext<f64> {
        self.try_to_market_context_typed().unwrap_or_else(|_| {
            let fallback = |quotes: [f64; 3]| {
                let dfs = quotes.into_iter().zip(TENORS).map(|(r, t)| (-r * t).exp());
                DiscountCurve::new(self.ref_date, TENORS.to_vec(), dfs.collect())
            };
            self.market_context(fallback(self.ois_quotes), fallback(self.fwd_quotes))
        })
    }

    /// Materialize a calibrated market context and report failures as text.
    pub fn try_to_market_context(&self) -> Result<MarketContext<f64>, String> {
        self.try_to_market_context_typed()
            .map_err(|error| error.to_string())
    }

    /// Strict typed variant of [`Self::try_to_market_context`].
    pub fn try_to_market_context_typed(&self) -> Result<MarketContext<f64>, PortfolioError> {
        let system = try_build_curve_system_typed(self)?;
        Ok(self.market_context(system.curves[0].clone(), system.curves[1].clone()))
    }
}
#[derive(Clone, Debug, PartialEq)]
pub enum PortfolioTrade {
    IrsSwap {
        id: usize,
        notional: f64,
        fixed_rate: f64,
        maturity_years: usize,
    },
    /// COS mark with contour repricing if the price or sensitivities fail
    /// bounds or change materially under series refinement.
    HestonEuropeanOption {
        id: usize,
        strike: f64,
        expiry: f64,
        is_call: bool,
        notional: f64,
    },
    ScriptedNote {
        id: usize,
        program: BytecodeProgram,
        expiry: f64,
    },
    BermudanSwaption {
        id: usize,
        notional: f64,
        fixed_rate: f64,
        exercise_years: Vec<usize>,
        maturity_years: usize,
        is_payer: bool,
        hw_a: f64,
        hw_sigma: f64,
    },
    /// Annual coupons, 30-day call notice, a 130% parity soft-call trigger and no dividends.
    ConvertibleBond {
        id: usize,
        notional: f64,
        /// Index into the snapshot's 1Y/2Y/5Y tenors; larger indices clamp to 5Y.
        maturity_tenor_idx: usize,
        conversion_ratio: f64,
        coupon_rate: f64,
        credit_spread: f64,
        call_price: Option<f64>,
        put_price: Option<f64>,
        steps: usize,
    },
}

impl PortfolioTrade {
    /// Identifier used for valuation and cache lookups.
    pub fn id(&self) -> usize {
        match self {
            Self::IrsSwap { id, .. }
            | Self::HestonEuropeanOption { id, .. }
            | Self::ScriptedNote { id, .. }
            | Self::BermudanSwaption { id, .. }
            | Self::ConvertibleBond { id, .. } => *id,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TradeValuation {
    pub id: usize,
    pub npv: f64,
    pub par_dv01: Vec<f64>,
    pub eq_delta: f64,
}
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PortfolioRiskSummary {
    pub total_npv: f64,
    pub total_par_dv01: Vec<f64>,
    pub total_eq_delta: f64,
    pub curve_recomputes: usize,
    pub trade_recomputes: usize,
    /// Per-call counters. The `total_*` fields below are lifetime counters;
    /// all other recompute fields describe only the current evaluation.
    pub last_curve_recomputes: usize,
    pub last_trade_recomputes: usize,
    pub total_curve_recomputes: usize,
    pub total_trade_recomputes: usize,
}

/// Bootstrap the OIS and forwarding curves used by the portfolio dependency
/// graph.  The three pillars are deliberately the contractual 1Y/2Y/5Y
/// maturities represented by the snapshot quote arrays (rather than array
/// indices interpreted as years).
pub fn build_curve_system(s: &MarketSnapshot) -> Arc<CalibratedCurveSystem> {
    try_build_curve_system(s).expect("curve calibration")
}

/// Fallible form of [`build_curve_system`].  Portfolio services should use
/// this form so malformed quotes are reported to the caller instead of being
/// converted into a panic (or, worse, an unconverged valuation).
pub fn try_build_curve_system(s: &MarketSnapshot) -> Result<Arc<CalibratedCurveSystem>, String> {
    try_build_curve_system_typed(s).map_err(|error| error.to_string())
}

/// Strict typed form of [`try_build_curve_system`].
///
/// The `String`-returning function remains as a compatibility adapter for
/// callers that already expose textual diagnostics.
pub fn try_build_curve_system_typed(
    s: &MarketSnapshot,
) -> Result<Arc<CalibratedCurveSystem>, PortfolioError> {
    let reference_date = s.ref_date;
    let calendar = BitsetCalendar::null_calendar();
    let mut ois = Vec::with_capacity(TENORS.len());
    let mut fwd = Vec::with_capacity(TENORS.len());
    for (i, years) in TENORS.into_iter().enumerate() {
        let end = calendar
            .try_advance(
                reference_date,
                Period::Years(years as i32),
                BusinessDayConvention::Unadjusted,
                false,
            )
            .map_err(|e| PortfolioError::CurveCalibration(format!("{years}Y maturity: {e}")))?;
        ois.push(ql_curves::OisSwapInstrument {
            start: reference_date,
            end,
            fixed_rate: s.ois_quotes[i],
            frequency: Frequency::Annual,
            day_counter: DayCounter::Act365Fixed,
        });
        fwd.push(ql_curves::IrsSwapInstrument {
            start: reference_date,
            end,
            fixed_rate: s.fwd_quotes[i],
            frequency: Frequency::Annual,
            day_counter: DayCounter::Act365Fixed,
        });
    }
    let ois_refs: Vec<&dyn ql_curves::SingleCurveHelper> = ois
        .iter()
        .map(|helper| helper as &dyn ql_curves::SingleCurveHelper)
        .collect();
    CalibratedCurveSystem::from_multicurve_helpers(reference_date, &ois_refs, &fwd)
        .map(Arc::new)
        .map_err(|e| PortfolioError::CurveCalibration(format!("curve calibration failed: {e:?}")))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CurveCacheFingerprint {
    ref_date: i32,
    ois_quotes: [u64; 3],
    fwd_quotes: [u64; 3],
}

struct CachedTradeValuation {
    trade: PortfolioTrade,
    market: Arc<MarketSnapshot>,
    valuation: TradeValuation,
}

impl PartialEq for CachedTradeValuation {
    fn eq(&self, other: &Self) -> bool {
        self.trade == other.trade
            && same_market_snapshot(&self.market, &other.market)
            && self.valuation == other.valuation
    }
}

fn curve_views<'a>(
    system: &'a CalibratedCurveSystem,
    parameters: &'a [TapeVar],
) -> [DiscountCurveSlice<'a, TapeVar>; 2] {
    let (ois, fwd) = parameters.split_at(system.ois_pillars);
    let [discount, forward] = [&system.curves[0], &system.curves[1]];
    [
        DiscountCurveSlice::new(discount.reference_date, &discount.times, ois),
        DiscountCurveSlice::new(forward.reference_date, &forward.times, fwd),
    ]
}

fn heston_price(
    params: HestonParams<f64>,
    spot: Dual<2>,
    strike: f64,
    expiry: f64,
    rate: Dual<2>,
    is_call: bool,
) -> Option<Dual<2>> {
    let params = HestonParams {
        v0: Dual::from_f64(params.v0),
        kappa: Dual::from_f64(params.kappa),
        theta: Dual::from_f64(params.theta),
        sigma_v: Dual::from_f64(params.sigma_v),
        rho: Dual::from_f64(params.rho),
    };
    let discounted_strike = strike * (-rate.val * expiry).exp();
    let (long, short, sign) = if is_call {
        (spot.val, discounted_strike, 1.)
    } else {
        (discounted_strike, spot.val, -1.)
    };
    let within_bounds = |price: &Dual<2>| {
        let eps = 64. * f64::EPSILON;
        price.all_lanes_finite()
            && price.val >= (long - short).max(0.) - eps * long
            && price.val <= long * (1. + eps)
            && (-eps..=1. + eps).contains(&(sign * price.d[0]))
    };
    let strike = Dual::from_f64(strike);
    let expiry = Dual::from_f64(expiry);
    let cos = |terms, width| {
        heston_cos_price(
            spot,
            strike,
            expiry,
            rate,
            Dual::zero(),
            &params,
            terms,
            width,
            is_call,
        )
    };
    // Vary both the interval and frequency cutoff. An unresolved series
    // can still give a plausible price while missing most of the delta.
    let coarse = cos(160, 10.);
    if within_bounds(&coarse) {
        let fine = cos(256, 12.);
        let gap = fine - coarse;
        let tol = spot.val * 1e-8;
        if within_bounds(&fine)
            && gap.val.abs() <= tol
            && gap.d[0].abs() <= 1e-8
            && gap.d[1].abs() <= tol * expiry.val.max(1.)
        {
            return Some(fine);
        }
    }
    // Reprice the whole dual so risk stays consistent with PV.
    try_price_optimal_contour_strip(
        &params,
        spot,
        &[strike],
        rate,
        Dual::zero(),
        expiry,
        is_call,
        &Default::default(),
    )
    .ok()?
    .pop()
    .filter(within_bounds)
}

#[derive(Default)]
pub struct PortfolioDag {
    cached_curves: Option<(CurveCacheFingerprint, Arc<CalibratedCurveSystem>)>,
    curve_recomputes: usize,
    cache: BTreeMap<usize, CachedTradeValuation>,
    trade_recomputes: usize,
    /// Lifetime number of curve recalibrations.  Unlike `curve_recomputes`,
    /// this value is never reset and is suitable for service telemetry.
    pub total_curve_recomputes: usize,
    /// Lifetime number of dirty trade valuations.
    pub total_trade_recomputes: usize,
}

impl PartialEq for PortfolioDag {
    fn eq(&self, other: &Self) -> bool {
        let cached_curves_equal = match (&self.cached_curves, &other.cached_curves) {
            (None, None) => true,
            (Some((left, _)), Some((right, _))) => left == right,
            _ => false,
        };
        cached_curves_equal
            && self.curve_recomputes == other.curve_recomputes
            && self.trade_recomputes == other.trade_recomputes
            && self.total_curve_recomputes == other.total_curve_recomputes
            && self.total_trade_recomputes == other.total_trade_recomputes
            && self.cache == other.cache
    }
}

impl PortfolioDag {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn evaluate_portfolio(
        &mut self,
        s: &MarketSnapshot,
        trades: &[PortfolioTrade],
    ) -> PortfolioRiskSummary {
        self.try_evaluate_portfolio(trades, s)
            .unwrap_or_else(|e| panic!("portfolio evaluation failed: {e}"))
    }

    /// Evaluate a portfolio and report duplicate IDs or curve calibration
    /// failures without panicking.  The argument order follows the canonical
    /// workflow (`trades`, then immutable market snapshot); the legacy
    /// `evaluate_portfolio(market, trades)` wrapper remains available.
    pub fn try_evaluate_portfolio(
        &mut self,
        trades: &[PortfolioTrade],
        s: &MarketSnapshot,
    ) -> Result<PortfolioRiskSummary, String> {
        self.try_evaluate_portfolio_typed(trades, s)
            .map_err(|error| error.to_string())
    }

    /// Strict portfolio evaluation with a typed operational error contract.
    ///
    /// This is the preferred service-facing entry point. The legacy
    /// [`Self::try_evaluate_portfolio`] adapter remains available for callers
    /// that require its `String` error type.
    pub fn try_evaluate_portfolio_typed(
        &mut self,
        trades: &[PortfolioTrade],
        s: &MarketSnapshot,
    ) -> Result<PortfolioRiskSummary, PortfolioError> {
        self.evaluate_internal(trades, s, true)
    }

    fn evaluate_internal(
        &mut self,
        trades: &[PortfolioTrade],
        s: &MarketSnapshot,
        reuse: bool,
    ) -> Result<PortfolioRiskSummary, PortfolioError> {
        let mut ids = BTreeSet::new();
        for trade in trades {
            let id = trade.id();
            if !ids.insert(id) {
                return Err(PortfolioError::DuplicateTradeId(id));
            }
        }
        let cached = if reuse {
            self.cached_curve_system(s)
        } else {
            None
        };
        let curve_recomputes = usize::from(cached.is_none());
        let curves = if let Some(curves) = cached {
            curves
        } else {
            try_build_curve_system_typed(s)?
        };
        // Cached contractual terms are finite, so derived equality also handles signed zero.
        let dirty: Vec<_> = trades
            .iter()
            .filter(|t| {
                !reuse
                    || self.cache.get(&t.id()).is_none_or(|entry| {
                        entry.trade != **t || !same_market_for_trade(&entry.market, s, t)
                    })
            })
            .collect();
        // Collect before propagating errors to preserve caller order across workers.
        let mut updates = BTreeMap::new();
        if !dirty.is_empty() {
            let values: Vec<_> = dirty
                .par_iter()
                .map(|t| Self::value_trade(t, s, &curves))
                .collect();
            let market = Arc::new(s.clone());
            for (trade, value) in dirty.into_iter().zip(values) {
                let valuation = value?;
                updates.insert(
                    valuation.id,
                    CachedTradeValuation {
                        trade: trade.clone(),
                        market: Arc::clone(&market),
                        valuation,
                    },
                );
            }
        }
        let mut total_npv = 0.0;
        let mut total_eq_delta = 0.0;
        let mut total_par_dv01 = Vec::new();
        // Sum in portfolio order and keep the live trade cache intact on overflow.
        for trade in trades {
            let id = trade.id();
            let valuation = &updates
                .get(&id)
                .or_else(|| self.cache.get(&id))
                .ok_or(PortfolioError::CacheUnavailable)?
                .valuation;
            let next_npv = total_npv + valuation.npv;
            let next_delta = total_eq_delta + valuation.eq_delta;
            if !next_npv.is_finite() {
                return Err(PortfolioError::Numerical(
                    "aggregated PV is non-finite".to_string(),
                ));
            }
            if !next_delta.is_finite() {
                return Err(PortfolioError::Numerical(
                    "aggregated equity delta is non-finite".to_string(),
                ));
            }
            total_npv = next_npv;
            total_eq_delta = next_delta;
            if total_par_dv01.len() < valuation.par_dv01.len() {
                total_par_dv01.resize(valuation.par_dv01.len(), 0.0);
            }
            for (bucket, value) in valuation.par_dv01.iter().enumerate() {
                let next = total_par_dv01[bucket] + value;
                if !next.is_finite() {
                    return Err(PortfolioError::Numerical(format!(
                        "aggregated rate bucket {bucket} is non-finite"
                    )));
                }
                total_par_dv01[bucket] = next;
            }
        }
        // Publish curves and marks together only after the whole book succeeds.
        self.curve_recomputes = curve_recomputes;
        self.trade_recomputes = updates.len();
        self.cached_curves = Some((s.curve_fingerprint(), curves));
        self.cache.retain(|id, _| ids.contains(id));
        self.cache.extend(updates);
        self.total_curve_recomputes += self.curve_recomputes;
        self.total_trade_recomputes += self.trade_recomputes;
        Ok(PortfolioRiskSummary {
            total_npv,
            total_eq_delta,
            total_par_dv01,
            curve_recomputes: self.curve_recomputes,
            trade_recomputes: self.trade_recomputes,
            last_curve_recomputes: self.curve_recomputes,
            last_trade_recomputes: self.trade_recomputes,
            total_curve_recomputes: self.total_curve_recomputes,
            total_trade_recomputes: self.total_trade_recomputes,
        })
    }

    /// Convenience alias for integrations that mirror the legacy
    /// `evaluate_portfolio(market, trades)` argument order.
    pub fn try_evaluate_portfolio_market_first(
        &mut self,
        s: &MarketSnapshot,
        trades: &[PortfolioTrade],
    ) -> Result<PortfolioRiskSummary, String> {
        self.try_evaluate_portfolio(trades, s)
    }

    /// Remove all cached trade valuations while retaining calibrated curves.
    pub fn clear_cache(&mut self) {
        self.cache.clear();
    }

    /// Remove both curve and trade caches.
    pub fn clear_all_caches(&mut self) {
        self.cached_curves = None;
        self.cache.clear();
    }

    /// Evaluate without consulting previously cached curves or trades.
    pub fn try_evaluate_portfolio_uncached(
        &mut self,
        trades: &[PortfolioTrade],
        s: &MarketSnapshot,
    ) -> Result<PortfolioRiskSummary, String> {
        self.try_evaluate_portfolio_uncached_typed(trades, s)
            .map_err(|error| error.to_string())
    }

    /// Strict typed form of [`Self::try_evaluate_portfolio_uncached`].
    pub fn try_evaluate_portfolio_uncached_typed(
        &mut self,
        trades: &[PortfolioTrade],
        s: &MarketSnapshot,
    ) -> Result<PortfolioRiskSummary, PortfolioError> {
        self.evaluate_internal(trades, s, false)
    }

    /// Share the last successful calibration if its date and curve quotes match.
    pub fn cached_curve_system(
        &self,
        market: &MarketSnapshot,
    ) -> Option<Arc<CalibratedCurveSystem>> {
        let (key, curves) = self.cached_curves.as_ref()?;
        (*key == market.curve_fingerprint()).then(|| Arc::clone(curves))
    }

    /// Number of currently cached (live) trade valuations.
    pub fn cached_trade_count(&self) -> usize {
        self.cache.len()
    }

    /// Last evaluated valuation for a live trade; does not trigger pricing.
    pub fn cached_trade_valuation(&self, id: usize) -> Option<&TradeValuation> {
        self.cache.get(&id).map(|entry| &entry.valuation)
    }

    fn value_trade(
        t: &PortfolioTrade,
        s: &MarketSnapshot,
        curves: &CalibratedCurveSystem,
    ) -> Result<TradeValuation, PortfolioError> {
        let invalid =
            |reason: &str| PortfolioError::Numerical(format!("trade {}: {reason}", t.id()));
        // Equity pricers depend on the curve through one continuous zero rate.
        // Price once with spot and rate tangents, then map the rate risk to quotes.
        let equity_inputs = |expiry: f64| {
            let (rate, risk) = curves
                .value_and_par_dv01(|params| curve_views(curves, params)[0].zero_rate(expiry));
            (
                Dual::<2>::variable(s.eq_spot, 0),
                Dual::<2>::variable(rate, 1),
                risk,
            )
        };
        let equity_value = |price: Dual<2>, mut par_dv01: Vec<f64>| {
            for quote in &mut par_dv01 {
                *quote *= price.d[1];
            }
            TradeValuation {
                id: t.id(),
                npv: price.val,
                eq_delta: price.d[0],
                par_dv01,
            }
        };
        Ok(match t {
            PortfolioTrade::IrsSwap {
                id,
                notional,
                fixed_rate,
                maturity_years,
            } => {
                if !notional.is_finite() || !fixed_rate.is_finite() || *maturity_years == 0 {
                    return Err(invalid("IRS requires finite terms and a positive maturity"));
                }
                let years = i32::try_from(*maturity_years)
                    .map_err(|_| invalid("IRS maturity out of range"))?;
                let calendar = Arc::new(BitsetCalendar::weekend_only());
                let bdc = BusinessDayConvention::Unadjusted;
                let termination_date = calendar
                    .try_advance(s.ref_date, Period::Years(years), bdc, false)
                    .map_err(|err| invalid(&err.to_string()))?;
                let spec = VanillaSwapSpec {
                    effective_date: s.ref_date,
                    termination_date,
                    notional: *notional,
                    fixed_rate_or_coupon: *fixed_rate,
                    fixed_tenor: Period::Years(1),
                    float_tenor: Period::Years(1),
                    calendar,
                    bdc,
                    fixed_dc: DayCounter::Act365Fixed,
                    float_dc: DayCounter::Act365Fixed,
                    swap_type: SwapType::Payer,
                };
                let resolved = spec
                    .try_resolve(s.ref_date)
                    .map_err(|err| invalid(&err.to_string()))?;
                let (npv, dv) = curves.value_and_par_dv01(|params| {
                    let [ois, fwd] = curve_views(curves, params);
                    resolved.npv(&ois, &fwd)
                });
                TradeValuation {
                    id: *id,
                    npv,
                    par_dv01: dv,
                    eq_delta: 0.,
                }
            }
            PortfolioTrade::BermudanSwaption {
                id,
                notional,
                fixed_rate,
                exercise_years,
                maturity_years,
                is_payer,
                hw_a,
                hw_sigma,
            } => {
                if !notional.is_finite()
                    || !fixed_rate.is_finite()
                    || *maturity_years > (Date::MAX.year() - s.ref_date.year()) as usize
                    || exercise_years.is_empty()
                    || exercise_years.iter().any(|year| year >= maturity_years)
                    || !(*hw_a * *maturity_years as f64).is_finite()
                    || !hw_sigma.is_finite()
                    || *hw_sigma < 0.0
                {
                    return Err(invalid("Bermudan schedule or model out of range"));
                }
                let swap = BermudanSwaption {
                    notional: *notional,
                    strike: *fixed_rate,
                    exercise_times: exercise_years.iter().map(|x| *x as f64).collect(),
                    swap_times: (0..=*maturity_years).map(|x| x as f64).collect(),
                    is_payer: *is_payer,
                    settlement: SwaptionSettlement::Physical,
                };
                let (npv, dv) = curves.value_and_par_dv01(|params| {
                    let [ois, fwd] = curve_views(curves, params);
                    HullWhiteBermudanTreeEngine { steps: 60 }.price(
                        &ql_models::HullWhite1F {
                            a: TapeVar::from_f64(*hw_a),
                            sigma: TapeVar::from_f64(*hw_sigma),
                        },
                        &ois,
                        &fwd,
                        &swap,
                    )
                });
                TradeValuation {
                    id: *id,
                    npv,
                    par_dv01: dv,
                    eq_delta: 0.0,
                }
            }
            PortfolioTrade::HestonEuropeanOption {
                strike,
                expiry,
                is_call,
                notional,
                ..
            } => {
                if !strike.is_finite()
                    || *strike < 0.0
                    || !expiry.is_finite()
                    || *expiry < 0.0
                    || !notional.is_finite()
                    || !s.eq_spot.is_finite()
                    || s.eq_spot <= 0.0
                    || !s.heston_params.is_valid()
                {
                    return Err(invalid("invalid Heston option terms or market"));
                }
                let (spot, rate, risk) = equity_inputs(*expiry);
                let price = heston_price(s.heston_params, spot, *strike, *expiry, rate, *is_call)
                    .ok_or_else(|| invalid("invalid Heston price or sensitivity"))?;
                equity_value(price * *notional, risk)
            }
            PortfolioTrade::ConvertibleBond {
                id,
                notional,
                maturity_tenor_idx,
                conversion_ratio,
                coupon_rate,
                credit_spread,
                call_price,
                put_price,
                steps,
            } => {
                use ql_fixed_income::{
                    ConvertibleBondSpec, NoticePeriodConvertibleSpec,
                    try_price_convertible_bond_with_notice,
                };

                let invalid = |message: &str| {
                    PortfolioError::InvalidConvertibleInput(format!("trade {id}: {message}"))
                };
                if !notional.is_finite() || !(1..=4096).contains(steps) {
                    return Err(invalid("invalid notional or step count"));
                }
                if *maturity_tenor_idx >= TENORS.len() {
                    return Err(invalid("maturity tenor index out of range"));
                }
                if !conversion_ratio.is_finite() || *conversion_ratio <= 0.0 {
                    return Err(invalid("invalid conversion ratio"));
                }
                let maturity = TENORS[*maturity_tenor_idx];
                let (spot, rate, risk) = equity_inputs(maturity);
                let spec = NoticePeriodConvertibleSpec {
                    bond: ConvertibleBondSpec {
                        spot,
                        conversion_ratio: Dual::from_value(*conversion_ratio),
                        face_value: Dual::from_value(100.0),
                        coupon_rate: Dual::from_value(*coupon_rate),
                        coupon_times: (1..=maturity as usize)
                            .map(|year| Dual::from_value(year as f64))
                            .collect(),
                        maturity: Dual::from_value(maturity),
                        rate,
                        div_yield: Dual::zero(),
                        credit_spread: Dual::from_value(*credit_spread),
                        vol: Dual::from_value(s.eq_vol),
                        call_price: call_price.map(Dual::from_value),
                        put_price: put_price.map(Dual::from_value),
                    },
                    notice_period: Dual::from_value(30.0 / 365.0),
                    soft_call_trigger_spot: Dual::from_value(130.0 / conversion_ratio),
                    dividend_time: None,
                    dividend_amount: Dual::zero(),
                };
                let price = try_price_convertible_bond_with_notice(&spec, *steps, *steps)
                    .map_err(|err| invalid(&err.to_string()))?
                    .0
                    * (*notional / 100.0);
                let valuation = equity_value(price, risk);
                if !price.all_lanes_finite() || valuation.par_dv01.iter().any(|x| !x.is_finite()) {
                    return Err(invalid("valuation or scaled risk overflow"));
                }
                valuation
            }
            PortfolioTrade::ScriptedNote {
                program, expiry, ..
            } => {
                if !expiry.is_finite() || *expiry < 0.0 || !s.eq_spot.is_finite() || s.eq_spot <= 0.
                {
                    return Err(invalid("invalid scripted note expiry or spot"));
                }
                let engine = ql_scripting::ScriptMcEngine {
                    n_paths: 1024,
                    seed: 42,
                };
                let (spot, rate, risk) = equity_inputs(*expiry);
                let vol = Dual::from_value(s.eq_vol);
                let price = if s.eq_vol.is_nan() {
                    // Legacy snapshots treat NaN volatility payloads as one cache key.
                    program.validate().map_err(|err| invalid(&err))?;
                    if std::alloc::Layout::array::<Dual<2>>(program.num_vars).is_err() {
                        return Err(invalid("script variable buffer out of range"));
                    }
                    engine.price_gbm(program, spot, vol, rate, Dual::zero())
                } else {
                    engine
                        .try_price_gbm(program, spot, vol, rate, Dual::zero())
                        .map_err(|err| invalid(&err.to_string()))?
                };
                equity_value(price, risk)
            }
        })
    }
}
